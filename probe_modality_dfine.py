"""Single-modality information probe on kfold5/fold_0 using vanilla D-FINE-XLarge.

Measures the true upper-bound object detection information carried independently by:
  - --modality ir    : 3-channel thermal infrared only (zero RGB/Depth, zero modality dropout)
  - --modality depth : 3-channel [depth_norm, depth_norm, valid_mask] only (zero RGB/IR)
  - --modality rgb   : 3-channel RGB only (optional clean reference)

Saves per-epoch metrics, best.pt, and full 12-class + 3-subdomain (jpg_360p / png_6dig / png_clip)
evaluation JSON so we can decide scientifically whether IR / Depth carry real complementary signal.
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DFineConfig, DFineForObjectDetection

from multimodal_config import ROOT
from prml.multimodal_dfine import read_three_modal_arrays
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_WEIGHTS,
    MULTI_SCALE_HW,
    ModelEMA,
    collate_fn,
    compute_metrics,
    jitter_ir,
    jitter_rgb,
    load_yolo_labels,
    pack_three_modal_tensor,
    resize_batch_multimodal,
    select_warm_map,
    sync_random_crop,
    sync_target_zoom_crop,
)
from train_prml_mmgdino_3modal import image_subdomain


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_modality(imgs: torch.Tensor, modality: str) -> torch.Tensor:
    """Slice 8-channel [rgb(3), ir(3), valid_mask(1), depth_norm(1)] -> 3-channel tensor."""
    if modality == "rgb":
        return imgs[:, 0:3].contiguous()
    if modality == "ir":
        return imgs[:, 3:6].contiguous()
    if modality == "depth":
        valid = imgs[:, 6:7]
        depth = imgs[:, 7:8]
        return torch.cat([depth, depth, valid], dim=1).contiguous()
    raise ValueError(f"Unknown modality: {modality}")


class SingleModalProbeDataset(Dataset):
    """Clean dataset with ZERO modality dropout so single-modality probes never receive blank inputs."""

    def __init__(
        self,
        items: list[tuple[Path, Path | None]],
        img_h: int,
        img_w: int,
        modality: str,
        train: bool,
        dedup_gt_iou: float = 0.90,
        zoom_crop_prob: float = 0.25,
        zoom_crop_scale: float = 0.45,
    ):
        self.items = items
        self.img_h = img_h
        self.img_w = img_w
        self.modality = modality
        self.train = train
        self.dedup_gt_iou = dedup_gt_iou if train else 0.0
        self.zoom_crop_prob = zoom_crop_prob if train else 0.0
        self.zoom_crop_scale = zoom_crop_scale
        self.p_crop = 0.70

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, label_dir = self.items[idx]
        rgb, ir, depth_ch = read_three_modal_arrays(p, include_raw_int=False)
        cls, xyxy = load_yolo_labels(p, label_dir=label_dir, dedup_iou=self.dedup_gt_iou)
        orig_h, orig_w = rgb.shape[:2]
        is_jpg = p.suffix.lower() == ".jpg"

        if self.train:
            if random.random() < self.p_crop:
                if (not is_jpg) and self.zoom_crop_prob > 0.0 and random.random() < (self.zoom_crop_prob / self.p_crop):
                    rgb, ir, depth_ch, cls, xyxy = sync_target_zoom_crop(
                        rgb, ir, depth_ch, cls, xyxy, min_scale=self.zoom_crop_scale, max_scale=0.65
                    )
                else:
                    rgb, ir, depth_ch, cls, xyxy = sync_random_crop(rgb, ir, depth_ch, cls, xyxy, min_scale=0.60)
            if random.random() < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                ir = np.ascontiguousarray(ir[:, ::-1])
                depth_ch = np.ascontiguousarray(depth_ch[:, ::-1])
                if len(xyxy):
                    xyxy = np.stack([1.0 - xyxy[:, 2], xyxy[:, 1], 1.0 - xyxy[:, 0], xyxy[:, 3]], axis=1)
            if self.modality == "rgb" and random.random() < 0.55:
                rgb = jitter_rgb(rgb)
            elif self.modality == "ir" and random.random() < 0.45:
                ir = jitter_ir(ir)

        tensor = pack_three_modal_tensor(rgb, ir, depth_ch, self.img_h, self.img_w)
        if len(xyxy):
            cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
            cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
            bw = xyxy[:, 2] - xyxy[:, 0]
            bh = xyxy[:, 3] - xyxy[:, 1]
            cxcywh = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
            gt_xyxy_px = xyxy * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
            gt_tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])) < 0.001
        else:
            cxcywh = np.zeros((0, 4), dtype=np.float32)
            gt_xyxy_px = np.zeros((0, 4), dtype=np.float32)
            gt_tiny = np.zeros((0,), dtype=bool)

        target = {
            "class_labels": torch.from_numpy(cls.copy()).long(),
            "boxes": torch.from_numpy(cxcywh),
            "orig_size": (orig_h, orig_w),
            "gt_xyxy_px": gt_xyxy_px,
            "gt_tiny": gt_tiny,
            "path": str(p),
        }
        return tensor, target


def build_single_modal_dfine(weights_dir: Path, num_labels: int = 12) -> DFineForObjectDetection:
    from safetensors.torch import load_file

    cfg = DFineConfig.from_pretrained(str(weights_dir), local_files_only=True)
    cfg.num_labels = num_labels
    model = DFineForObjectDetection.from_pretrained(
        str(weights_dir),
        config=cfg,
        ignore_mismatched_sizes=True,
        local_files_only=True,
        use_kernels=False,
    )
    model.config.eval_size = None
    model.config.anchor_image_size = None
    model.config.use_kernels = False
    warm_map = select_warm_map(weights_dir)
    if warm_map:
        ckpt = load_file(str(weights_dir / "model.safetensors"))
        src_num_classes = 80
        for k, v in ckpt.items():
            if k.endswith("enc_score_head.bias") and v.ndim == 1:
                src_num_classes = int(v.shape[0])
                break
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        msd = model.state_dict()
        copied = 0
        for key, tensor in msd.items():
            if key not in ckpt or ckpt[key].shape == tensor.shape:
                continue
            src = ckpt[key]
            if src.shape[0] == src_num_classes and tensor.shape[0] == num_labels:
                with torch.no_grad():
                    if tensor.ndim == 1:
                        tensor.fill_(prior_bias)
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                copied += 1
            elif src.shape[0] == src_num_classes + 1 and tensor.shape[0] == num_labels + 1:
                with torch.no_grad():
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                    tensor[-1].copy_(src[-1])
                copied += 1
        print(f"Warm-started {copied} classification head tensors ({len(warm_map)}/{num_labels} classes).", flush=True)
    return model


@torch.no_grad()
def evaluate_probe(model, val_loader, modality: str, max_det: int = 100) -> dict:
    model.eval()
    records = []
    for imgs, targets in val_loader:
        x = extract_modality(imgs, modality).cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=x)
        logits = out.logits.float().sigmoid()
        boxes = out.pred_boxes.float()
        B, Q, C = logits.shape
        for bi in range(B):
            h, w = targets[bi]["orig_size"]
            flat = logits[bi].reshape(-1)
            k = min(max_det, flat.numel())
            scores, flat_idx = torch.topk(flat, k)
            q_idx = flat_idx // C
            cls_idx = flat_idx % C
            b = boxes[bi, q_idx]
            cx, cy, bw, bh = b[:, 0] * w, b[:, 1] * h, b[:, 2] * w, b[:, 3] * h
            x1 = (cx - bw * 0.5).clamp(0.0, float(w))
            y1 = (cy - bh * 0.5).clamp(0.0, float(h))
            x2 = (cx + bw * 0.5).clamp(0.0, float(w))
            y2 = (cy + bh * 0.5).clamp(0.0, float(h))
            pred = torch.stack([x1, y1, x2, y2, scores, cls_idx.float()], dim=1).cpu().numpy()
            pred = pred[pred[:, 4] >= 0.001]

            records.append(
                {
                    "gt": targets[bi]["gt_xyxy_px"],
                    "gt_cls": targets[bi]["class_labels"].numpy(),
                    "tiny": targets[bi]["gt_tiny"],
                    "pred": pred,
                    "sub": image_subdomain(Path(targets[bi]["path"])),
                }
            )

    res = {"all": compute_metrics(records)}
    for sub in ("jpg_360p", "png_6dig", "png_clip"):
        sub_recs = [r for r in records if r["sub"] == sub]
        if sub_recs:
            res[sub] = compute_metrics(sub_recs)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--modality", choices=("ir", "depth", "rgb"), required=True)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--train-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/train.txt")
    ap.add_argument("--val-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--img-h", type=int, default=704)
    ap.add_argument("--img-w", type=int, default=1280)
    ap.add_argument("--jpg-weight", type=float, default=2.0)
    ap.add_argument("--lr-backbone", type=float, default=3.0e-5)
    ap.add_argument("--lr-head", type=float, default=2.5e-4)
    ap.add_argument("--weight-decay", type=float, default=2.0e-4)
    ap.add_argument("--grad-clip-norm", type=float, default=5.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    seed_everything(args.seed)
    run_dir = ROOT / "runs" / args.name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    train_paths = [Path(ln.strip()) for ln in args.train_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_paths = [Path(ln.strip()) for ln in args.val_list.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_items: list[tuple[Path, Path | None]] = []
    for p in train_paths:
        # For depth probe, skip .jpg images during training (100% empty depth) so gradients stay clean.
        if args.modality == "depth" and p.suffix.lower() == ".jpg":
            continue
        train_items.append((p, None))
        if p.suffix.lower() == ".jpg" and args.jpg_weight > 1.0:
            for _ in range(int(round(args.jpg_weight)) - 1):
                train_items.append((p, None))
        else:
            cls, _ = load_yolo_labels(p, label_dir=None)
            if len(cls):
                if 11 in cls or 10 in cls:
                    for _ in range(3):
                        train_items.append((p, None))
                elif 7 in cls:
                    train_items.append((p, None))

    val_items = [(p, None) for p in val_paths]
    print(f"[{args.name}] modality={args.modality} train_items={len(train_items)} val={len(val_items)} epochs={args.epochs}", flush=True)

    model = build_single_modal_dfine(args.weights, num_labels=len(CLASS_NAMES)).cuda()
    load_h = max(args.img_h, max(hw[0] for hw in MULTI_SCALE_HW))
    load_w = max(args.img_w, max(hw[1] for hw in MULTI_SCALE_HW))

    train_ds = SingleModalProbeDataset(
        train_items, load_h, load_w, modality=args.modality, train=True, dedup_gt_iou=0.90, zoom_crop_prob=0.25, zoom_crop_scale=0.45
    )
    val_ds = SingleModalProbeDataset(val_items, args.img_h, args.img_w, modality=args.modality, train=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        pin_memory=True, collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
        pin_memory=True, collate_fn=collate_fn,
    )

    bb_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "model.backbone" in n:
            bb_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr_backbone}, {"params": head_params, "lr": args.lr_head}],
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / float(args.grad_accum))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay)

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "loss", "gn", "mAP50-95", "mAP50", "mAP75", "jpg", "png_6dig", "png_clip", "sec"])

    best_map = -1.0
    best_eval = None
    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        if epoch > args.epochs - 2:
            train_ds.zoom_crop_prob = 0.0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = gnorm_sum = 0.0
        n_batches = n_opt = 0
        for bi, (imgs, targets) in enumerate(train_loader, 1):
            imgs = imgs.cuda(non_blocking=True)
            target_hw = (args.img_h, args.img_w) if epoch > args.epochs - 2 else random.choice(MULTI_SCALE_HW)
            if imgs.shape[-2:] != target_hw:
                imgs = resize_batch_multimodal(imgs, target_hw)
            x = extract_modality(imgs, args.modality)
            labels = [
                {"class_labels": t["class_labels"].cuda(non_blocking=True), "boxes": t["boxes"].cuda(non_blocking=True)}
                for t in targets
            ]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=x, labels=labels).loss
            (loss / float(args.grad_accum)).backward()
            loss_sum += float(loss.detach())
            n_batches += 1
            if (bi % args.grad_accum == 0) or (bi == len(train_loader)):
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                gnorm_sum += gn
                n_opt += 1

        ev = evaluate_probe(ema.ema, val_loader, args.modality)
        a = ev["all"]
        j_ap = ev.get("jpg_360p", {}).get("mAP50-95", 0.0)
        p6_ap = ev.get("png_6dig", {}).get("mAP50-95", 0.0)
        pc_ap = ev.get("png_clip", {}).get("mAP50-95", 0.0)
        dt = monotonic() - t0
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, round(loss_sum / max(1, n_batches), 4), round(gnorm_sum / max(1, n_opt), 2),
                a["mAP50-95"], a["mAP50"], a["mAP75"], j_ap, p6_ap, pc_ap, round(dt, 1),
            ])
        mark = ""
        if a["mAP50-95"] > best_map:
            best_map = a["mAP50-95"]
            best_eval = ev
            torch.save({"epoch": epoch, "modality": args.modality, "mAP50-95": best_map, "model_state_dict": ema.ema.state_dict()}, run_dir / "weights/best.pt")
            (run_dir / "best_eval.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
            mark = " *BEST*"
        print(
            f"Ep {epoch:02d}/{args.epochs} | loss={loss_sum/max(1,n_batches):.3f} gn={gnorm_sum/max(1,n_opt):.1f} | "
            f"ALL={a['mAP50-95']:.5f} (50={a['mAP50']:.4f}, 75={a['mAP75']:.4f}) | "
            f"jpg={j_ap:.4f} p6={p6_ap:.4f} pc={pc_ap:.4f} | {dt:.1f}s{mark}",
            flush=True,
        )

    print(f"\n=== [{args.name}] DONE! Best mAP50-95 = {best_map:.5f} ===", flush=True)
    if best_eval:
        print(f"{'Class':12s} | {'Inst':>4s} | {'mAP50':>6s} | {'mAP75':>6s} | {'mAP50-95':>8s}", flush=True)
        for cname, cm in best_eval["all"]["per_class"].items():
            print(f"{cname:12s} | {cm['instances']:4d} | {cm['mAP50']:6.4f} | {cm['mAP75']:6.4f} | {cm['mAP50-95']:8.4f}", flush=True)


if __name__ == "__main__":
    main()
