"""Train, validate (with 12-class + 3-subdomain metrics), and export 3-modal MM-GroundingDINO-Large.

Builds on `openmmlab-community/mm_grounding_dino_large_all` (Swin-Large, 5 feature levels from
stride-4, 900 object queries, Objects365 + V3Det + OpenImages + GoldG + COCO) upgraded with
Zero-Conv 3-modal Swin MidFusion (RGB + IR + 2ch Physical Depth).
"""

import argparse
from collections import Counter
import copy
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

from multimodal_config import ROOT
from prml.multimodal_dfine import read_three_modal_arrays
from prml.multimodal_mmgdino import (
    build_multimodal_mmgdino,
    build_prml12_text_inputs,
    enable_mmgdino_encoder_ckpt,
)
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    ModelEMA,
    ThreeModalCopyPasteBank,
    _box_area,
    _cell_index,
    _tile_rects,
    average_state_dicts,
    build_train_items,
    compute_metrics,
    fuse_local_tiles,
    jitter_ir,
    jitter_rgb,
    load_yolo_labels,
    resize_batch_multimodal,
    seed_everything,
    sync_random_crop,
    sync_target_zoom_crop,
)

DEFAULT_WEIGHTS = ROOT.parent / "weights/mm-grounding-dino-large-all"
DEFAULT_TRAIN_LIST = ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/train.txt"
DEFAULT_VAL_LIST = ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt"
DEFAULT_TEST_DIR = ROOT / "data/Test1000/visible"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 16:9 multi-scale pool (multiples of 32) fitting cleanly in 24GB 4090 @ bs=2 with stride-4 5-scale pyramid.
MMGDINO_SCALE_HW = [
    (608, 1088),
    (640, 1152),
    (672, 1216),
    (704, 1280),
]


class CPUModelEMA:
    """Zero-VRAM EMA tracking FP32 shadow weights on CPU (updates only trainable params)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = float(decay)
        self.updates = 0
        self.trainable_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        self.shadow = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        msd = model.state_dict()
        for k in self.trainable_keys:
            src = msd[k].detach().cpu()
            v = self.shadow[k]
            if src.is_floating_point():
                v.mul_(d).add_(src.float(), alpha=1.0 - d)
            else:
                v.copy_(src)

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def image_subdomain(path: Path) -> str:
    if path.suffix.lower() == ".jpg":
        return "jpg"
    return "png_6dig" if path.stem.isdigit() and len(path.stem) == 6 else "png_clip"


def pack_three_modal_mmgdino(
    rgb: np.ndarray,
    ir: np.ndarray,
    depth_2ch: np.ndarray,
    img_h: int,
    img_w: int,
) -> torch.Tensor:
    """Pack [RGB(3), IR(3), Depth(2)] with ImageNet norm on RGB/IR and [0,1] physical depth."""
    if rgb.shape[:2] != (img_h, img_w):
        interp = cv2.INTER_AREA if rgb.shape[0] > img_h else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (img_w, img_h), interpolation=interp)
        ir = cv2.resize(ir, (img_w, img_h), interpolation=interp)
        depth_2ch = cv2.resize(depth_2ch, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    rgb_f = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    ir_f = (ir.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.concatenate([rgb_f, ir_f, depth_2ch.astype(np.float32)], axis=2)  # (H, W, 8)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class PRMLThreeModalMMGDINODataset(Dataset):
    def __init__(
        self,
        items: list[tuple[Path, Path | None]],
        img_h: int,
        img_w: int,
        train: bool = True,
        dedup_gt_iou: float = 0.90,
        cutout_bank: ThreeModalCopyPasteBank | None = None,
        copypaste_prob: float = 0.0,
        zoom_crop_prob: float = 0.0,
        modality_drop_prob: float = 0.05,
    ):
        self.items = list(items)
        self.img_h = img_h
        self.img_w = img_w
        self.train = train
        self.dedup_gt_iou = dedup_gt_iou
        self.cutout_bank = cutout_bank
        self.copypaste_prob = copypaste_prob
        self.zoom_crop_prob = zoom_crop_prob
        self.modality_drop_prob = modality_drop_prob
        self.min_crop_scale = 0.60
        self.p_crop = 0.70

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img_path, label_dir = self.items[idx]
        rgb, ir, depth_2ch = read_three_modal_arrays(img_path, include_raw_int=False)
        orig_h, orig_w = rgb.shape[:2]
        cls, xyxy = load_yolo_labels(
            img_path,
            label_dir=label_dir,
            dedup_iou=self.dedup_gt_iou if self.train else 0.0,
        )

        if self.train:
            if self.cutout_bank is not None and self.copypaste_prob > 0.0 and img_path.suffix.lower() == ".png":
                if random.random() < self.copypaste_prob:
                    rgb, ir, depth_2ch, cls, xyxy = self.cutout_bank.apply(
                        False, rgb, ir, depth_2ch, cls, xyxy
                    )

            did_zoom = False
            if self.zoom_crop_prob > 0.0 and len(cls) > 0 and img_path.suffix.lower() == ".png":
                if random.random() < self.zoom_crop_prob:
                    rgb, ir, depth_2ch, cls, xyxy = sync_target_zoom_crop(rgb, ir, depth_2ch, cls, xyxy)
                    did_zoom = True
            if (not did_zoom) and random.random() < self.p_crop:
                rgb, ir, depth_2ch, cls, xyxy = sync_random_crop(
                    rgb, ir, depth_2ch, cls, xyxy, min_scale=self.min_crop_scale
                )

            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                ir = np.ascontiguousarray(ir[:, ::-1])
                depth_2ch = np.ascontiguousarray(depth_2ch[:, ::-1])
                if len(xyxy):
                    x1 = 1.0 - xyxy[:, 2]
                    x2 = 1.0 - xyxy[:, 0]
                    xyxy = np.stack([x1, xyxy[:, 1], x2, xyxy[:, 3]], axis=1)

            if random.random() < 0.5:
                rgb = jitter_rgb(rgb)
                ir = jitter_ir(ir)

            if self.modality_drop_prob > 0.0 and random.random() < self.modality_drop_prob:
                if random.random() < 0.5:
                    depth_2ch = np.zeros_like(depth_2ch)
                else:
                    ir = np.zeros_like(ir)

        if len(xyxy):
            cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
            cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
            bw = np.clip(xyxy[:, 2] - xyxy[:, 0], 1e-4, 1.0)
            bh = np.clip(xyxy[:, 3] - xyxy[:, 1], 1e-4, 1.0)
            boxes_cxcywh = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
            gt_xyxy_px = (xyxy * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)).astype(np.float32)
            areas = (gt_xyxy_px[:, 2] - gt_xyxy_px[:, 0]) * (gt_xyxy_px[:, 3] - gt_xyxy_px[:, 1])
            gt_tiny = (areas / float(orig_h * orig_w)) < 0.001
        else:
            boxes_cxcywh = np.zeros((0, 4), dtype=np.float32)
            gt_xyxy_px = np.zeros((0, 4), dtype=np.float32)
            gt_tiny = np.zeros((0,), dtype=bool)

        tensor = pack_three_modal_mmgdino(rgb, ir, depth_2ch, self.img_h, self.img_w)
        target = {
            "class_labels": torch.from_numpy(cls.astype(np.int64)),
            "boxes": torch.from_numpy(boxes_cxcywh),
            "orig_size": (orig_h, orig_w),
            "path": str(img_path),
            "ext": img_path.suffix.lower(),
            "subdomain": image_subdomain(img_path),
            "gt_xyxy_px": gt_xyxy_px,
            "gt_tiny": gt_tiny,
        }
        return tensor, target


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


def _expand_text(text_pack: dict[str, torch.Tensor], bsz: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = text_pack["input_ids"].expand(bsz, -1).contiguous()
    mask = text_pack["attention_mask"].expand(bsz, -1).contiguous()
    ttype = text_pack["token_type_ids"].expand(bsz, -1).contiguous()
    return ids, mask, ttype


def _decode_outputs(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    norm_lmap: torch.Tensor,
    orig_shapes: list[tuple[int, int]],
    max_det: int = 100,
    conf_thr: float = 0.001,
) -> list[np.ndarray]:
    """Decode (B, 900, seq_len) token logits + (B, 900, 4) cxcywh boxes -> list of [x1,y1,x2,y2,conf,cls]."""
    tok_probs = logits[:, :, : norm_lmap.shape[1]].float().sigmoid()  # (B, 900, L)
    cls_probs = torch.matmul(tok_probs, norm_lmap.t().float())        # (B, 900, 12)
    boxes = pred_boxes.float()
    bsz, _, num_c = cls_probs.shape
    results = []
    for b in range(bsz):
        orig_h, orig_w = orig_shapes[b]
        flat = cls_probs[b].reshape(-1)
        topk_scores, topk_idx = torch.topk(flat, k=min(max_det, flat.numel()))
        q_idx = topk_idx // num_c
        c_idx = topk_idx % num_c
        cx, cy, bw, bh = boxes[b][q_idx].unbind(-1)
        x1 = torch.clamp((cx - 0.5 * bw) * orig_w, 0.0, float(orig_w))
        y1 = torch.clamp((cy - 0.5 * bh) * orig_h, 0.0, float(orig_h))
        x2 = torch.clamp((cx + 0.5 * bw) * orig_w, 0.0, float(orig_w))
        y2 = torch.clamp((cy + 0.5 * bh) * orig_h, 0.0, float(orig_h))
        keep = (x2 > x1) & (y2 > y1) & (topk_scores >= conf_thr)
        arr = torch.stack(
            [x1[keep], y1[keep], x2[keep], y2[keep], topk_scores[keep], c_idx[keep].float()], dim=-1
        ).cpu().numpy()
        results.append(arr.astype(np.float32))
    return results


@torch.no_grad()
def predict_batch(
    model,
    text_pack: dict[str, torch.Tensor],
    tensors: list[torch.Tensor],
    orig_shapes: list[tuple[int, int]],
    max_det: int = 100,
    conf_thr: float = 0.001,
) -> list[np.ndarray]:
    batch = torch.stack(tensors, dim=0).cuda(non_blocking=True)
    bsz, _, h, w = batch.shape
    ids, amask, ttype = _expand_text(text_pack, bsz)
    pmask = torch.ones((bsz, h, w), dtype=torch.long, device=batch.device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            pixel_values=batch,
            pixel_mask=pmask,
            input_ids=ids,
            attention_mask=amask,
            token_type_ids=ttype,
        )
    return _decode_outputs(out.logits, out.pred_boxes, text_pack["norm_label_map"], orig_shapes, max_det=max_det, conf_thr=conf_thr)


@torch.no_grad()
def evaluate(model, val_loader, text_pack: dict[str, torch.Tensor], max_det: int = 100, conf_thr: float = 0.001):
    model.eval()
    records = []
    for imgs, targets in val_loader:
        imgs = imgs.cuda(non_blocking=True)
        bsz, _, h, w = imgs.shape
        ids, amask, ttype = _expand_text(text_pack, bsz)
        pmask = torch.ones((bsz, h, w), dtype=torch.long, device=imgs.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                pixel_values=imgs,
                pixel_mask=pmask,
                input_ids=ids,
                attention_mask=amask,
                token_type_ids=ttype,
            )
        preds = _decode_outputs(
            out.logits,
            out.pred_boxes,
            text_pack["norm_label_map"],
            [t["orig_size"] for t in targets],
            max_det=max_det,
            conf_thr=conf_thr,
        )
        for t, pred in zip(targets, preds):
            records.append({
                "path": t["path"],
                "ext": t["ext"],
                "subdomain": t["subdomain"],
                "gt": t["gt_xyxy_px"].astype(np.float32),
                "gt_cls": t["class_labels"].numpy().astype(np.float32),
                "tiny": t["gt_tiny"],
                "pred": pred.astype(np.float32),
            })

    return {
        "all": compute_metrics(records),
        "png_1080p": compute_metrics(records, lambda r: r["ext"] == ".png"),
        "jpg_360p": compute_metrics(records, lambda r: r["ext"] == ".jpg"),
        "png_6dig": compute_metrics(records, lambda r: r["subdomain"] == "png_6dig"),
        "png_clip": compute_metrics(records, lambda r: r["subdomain"] == "png_clip"),
    }


def build_optimizer(model, lr: float, lr_backbone: float, lr_aux: float, weight_decay: float):
    """Official MM-GroundingDINO differential LR: 0.1x on backbone, sampling_offsets, reference_points."""
    buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

    def _add(p: torch.nn.Parameter, p_lr: float, p_wd: float) -> None:
        key = (round(float(p_lr), 10), round(float(p_wd), 10))
        buckets.setdefault(key, []).append(p)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if ((p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower())) else weight_decay
        if "depth_stem" in name or "fusion_s0" in name:
            _add(p, lr_aux, wd)
        elif "ir_embeddings" in name or "ir_stage0_blocks" in name:
            _add(p, lr_backbone * 2.0, wd)
        elif "model.backbone" in name:
            _add(p, lr_backbone, wd)
        elif "sampling_offsets" in name or "reference_points" in name:
            _add(p, lr * 0.1, wd)
        elif "bbox_embed" in name:
            _add(p, lr * 0.5, wd)
        else:
            _add(p, lr, wd)

    groups = [{"params": params, "lr": p_lr, "weight_decay": p_wd} for (p_lr, p_wd), params in buckets.items()]
    lrs = sorted({g["lr"] for g in groups})
    print(f"Optimizer groups: {len(groups)} | LR levels: {[f'{x:.1e}' for x in lrs]}", flush=True)
    return torch.optim.AdamW(groups, betas=(0.9, 0.999))


def train(args) -> None:
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)

    run_dir = ROOT / "runs" / args.name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_items = build_train_items(args)
    val_paths = [Path(line.strip()) for line in args.val_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_items = [(p, None) for p in val_paths]

    cutout_bank = None
    if args.copypaste_prob > 0.0:
        cutout_bank = ThreeModalCopyPasteBank(
            train_items,
            dedup_iou=args.dedup_gt_iou,
            include_raw_int=False,
            test_cp_json=args.test_cp_json,
        )

    train_ds = PRMLThreeModalMMGDINODataset(
        train_items,
        img_h=args.img_h,
        img_w=args.img_w,
        train=True,
        dedup_gt_iou=args.dedup_gt_iou,
        cutout_bank=cutout_bank,
        copypaste_prob=args.copypaste_prob,
        zoom_crop_prob=args.zoom_crop_prob,
        modality_drop_prob=args.modality_drop_prob,
    )
    val_ds = PRMLThreeModalMMGDINODataset(
        val_items,
        img_h=args.img_h,
        img_w=args.img_w,
        train=False,
        dedup_gt_iou=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch),
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = build_multimodal_mmgdino(
        args.weights,
        freeze_text_backbone=not args.unfreeze_text,
        grad_ckpt=args.grad_ckpt,
        rgb_only_arch=args.rgb_only,
    ).cuda()
    text_pack = build_prml12_text_inputs(args.weights, device="cuda")

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(
        f"MM-GroundingDINO-Large 3-Modal | total={total_params:.2f}M trainable={trainable_params:.2f}M | "
        f"train={len(train_ds)} val={len(val_ds)} | bs={args.batch}x{args.grad_accum} | img={args.img_h}x{args.img_w}",
        flush=True,
    )

    resolved = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    resolved["total_params_m"] = round(total_params, 2)
    resolved["trainable_params_m"] = round(trainable_params, 2)
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    optimizer = build_optimizer(
        model,
        lr=args.lr,
        lr_backbone=args.lr_backbone,
        lr_aux=args.lr_aux,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(round(steps_per_epoch * args.warmup_epochs)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = CPUModelEMA(model, decay=args.ema_decay)
    if args.grad_ckpt:
        enable_mmgdino_encoder_ckpt(model)

    if not args.full_data and not args.skip_ep0_eval:
        ev0 = evaluate(model, val_loader, text_pack, max_det=args.max_det)
        en = model.model.backbone.conv_encoder.model.swin.embeddings.injection_energies() if not args.rgb_only else {}
        print(
            f"Ep 00 (Zero-Conv identity) | mAP50-95={ev0['all']['mAP50-95']:.5f} (50={ev0['all']['mAP50']:.4f}) | "
            f"jpg={ev0['jpg_360p']['mAP50-95']:.4f} p6={ev0['png_6dig']['mAP50-95']:.4f} pc={ev0['png_clip']['mAP50-95']:.4f} | en={en}",
            flush=True,
        )

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "train_loss", "grad_norm", "mAP50-95", "mAP50", "mAP75",
            "jpg_mAP", "png6_mAP", "pngc_mAP", "recall@0.25", "aux_s0", "epoch_sec",
        ])

    best_map = -1.0
    best_eval = None
    swa_states: list[dict] = []
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        if args.close_copypaste_epochs > 0 and epoch > args.epochs - args.close_copypaste_epochs:
            train_ds.copypaste_prob = 0.0
        else:
            train_ds.copypaste_prob = args.copypaste_prob

        if args.close_mosaic_epochs > 0 and epoch > args.epochs - args.close_mosaic_epochs:
            train_ds.zoom_crop_prob = 0.0
            train_ds.min_crop_scale = 0.78
            train_ds.p_crop = 0.40
        else:
            train_ds.zoom_crop_prob = args.zoom_crop_prob
            train_ds.min_crop_scale = 0.60
            train_ds.p_crop = 0.70

        model.train()
        if not args.unfreeze_text:
            model.model.text_backbone.eval()

        loss_sum = 0.0
        gnorm_sum = 0.0
        n_batches = 0
        n_opt = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.cuda(non_blocking=True)
            if args.multi_scale:
                target_hw = (args.img_h, args.img_w) if epoch > args.epochs - args.close_mosaic_epochs else random.choice(MMGDINO_SCALE_HW)
                imgs = resize_batch_multimodal(imgs, target_hw)

            bsz, _, h, w = imgs.shape
            ids, amask, ttype = _expand_text(text_pack, bsz)
            pmask = torch.ones((bsz, h, w), dtype=torch.long, device=imgs.device)
            labels = [
                {
                    "class_labels": t["class_labels"].cuda(non_blocking=True),
                    "boxes": t["boxes"].cuda(non_blocking=True),
                }
                for t in targets
            ]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    pixel_values=imgs,
                    pixel_mask=pmask,
                    input_ids=ids,
                    attention_mask=amask,
                    token_type_ids=ttype,
                    labels=labels,
                )
                loss = out.loss

            if not torch.isfinite(loss):
                print(f"  [WARN] Non-finite loss at ep={epoch} batch={b_idx}: {loss.item()} -> skipping", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_sum += float(loss.detach().item())
            n_batches += 1
            (loss / args.grad_accum).backward()

            if (b_idx % args.grad_accum == 0) or (b_idx == len(train_loader)):
                gnorm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=args.grad_clip,
                )
                if torch.isfinite(gnorm):
                    optimizer.step()
                    scheduler.step()
                    ema.update(model)
                    gnorm_sum += float(gnorm.item())
                    n_opt += 1
                    opt_step += 1
                else:
                    print(f"  [WARN] Non-finite grad norm at ep={epoch} batch={b_idx} -> skipped step", flush=True)
                optimizer.zero_grad(set_to_none=True)

            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            if b_idx % 150 == 0:
                print(
                    f"  [ep {epoch:02d}/{args.epochs}] batch {b_idx}/{len(train_loader)} | "
                    f"loss={loss_sum/max(1,n_batches):.4f} | elapsed={monotonic()-t0:.0f}s",
                    flush=True,
                )

        dt = monotonic() - t0
        avg_loss = loss_sum / max(1, n_batches)
        avg_gn = gnorm_sum / max(1, n_opt)
        en = model.model.backbone.conv_encoder.model.swin.embeddings.injection_energies() if not args.rgb_only else {"s0": 0.0}

        if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
            swa_states.append(ema.state_dict_cpu())

        if not args.full_data:
            # Swap EMA weights into model temporarily for zero-extra-VRAM evaluation
            live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow, strict=True)
            ev = evaluate(model, val_loader, text_pack, max_det=args.max_det)
            model.load_state_dict(live_sd, strict=True)
            del live_sd
            m_all = ev["all"]
            print(
                f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} gn={avg_gn:.2f} | "
                f"mAP50-95={m_all['mAP50-95']:.5f} (50={m_all['mAP50']:.4f} 75={m_all['mAP75']:.4f}) | "
                f"jpg={ev['jpg_360p']['mAP50-95']:.4f} p6={ev['png_6dig']['mAP50-95']:.4f} pc={ev['png_clip']['mAP50-95']:.4f} | "
                f"r@25={m_all['recall@0.25']:.4f} aux={en['s0']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, round(avg_loss, 5), round(avg_gn, 3),
                    m_all["mAP50-95"], m_all["mAP50"], m_all["mAP75"],
                    ev["jpg_360p"]["mAP50-95"], ev["png_6dig"]["mAP50-95"], ev["png_clip"]["mAP50-95"],
                    m_all["recall@0.25"], en["s0"], round(dt, 1),
                ])
            if m_all["mAP50-95"] > best_map:
                best_map = m_all["mAP50-95"]
                best_eval = ev
                torch.save(
                    {"model": ema.state_dict_cpu(), "epoch": epoch, "mAP50-95": best_map, "rgb_only": args.rgb_only},
                    weights_dir / "best.pt",
                )
                (run_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
                per_str = " | ".join(f"{k}:{v['mAP50-95']:.3f}" for k, v in m_all["per_class"].items())
                print(f"  [BEST {best_map:.5f}] {per_str}", flush=True)
        else:
            print(
                f"Ep {epoch:02d}/{args.epochs} [full_data] | loss={avg_loss:.4f} gn={avg_gn:.2f} | "
                f"aux={en['s0']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, round(avg_loss, 5), round(avg_gn, 3),
                    "", "", "", "", "", "", "", en["s0"], round(dt, 1),
                ])

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    torch.save({"model": ema.state_dict_cpu(), "epoch": args.epochs, "rgb_only": args.rgb_only}, weights_dir / "last.pt")

    if swa_states:
        swa_sd = average_state_dicts(swa_states)
        torch.save({"model": swa_sd, "epochs": len(swa_states), "rgb_only": args.rgb_only}, weights_dir / "swa.pt")
        print(f"Saved SWA checkpoint averaging last {len(swa_states)} EMA epochs -> {weights_dir / 'swa.pt'}", flush=True)
        if not args.full_data:
            model.load_state_dict(swa_sd, strict=True)
            swa_ev = evaluate(model, val_loader, text_pack, max_det=args.max_det)
            (run_dir / "swa_metrics.json").write_text(json.dumps(swa_ev, indent=2) + "\n", encoding="utf-8")
            per_str = " | ".join(f"{k}:{v['mAP50-95']:.3f}" for k, v in swa_ev["all"]["per_class"].items())
            print(
                f"SWA Eval | mAP50-95={swa_ev['all']['mAP50-95']:.5f} (50={swa_ev['all']['mAP50']:.4f}) | "
                f"jpg={swa_ev['jpg_360p']['mAP50-95']:.4f} p6={swa_ev['png_6dig']['mAP50-95']:.4f} pc={swa_ev['png_clip']['mAP50-95']:.4f}",
                flush=True,
            )
            print(f"  [SWA per-cls] {per_str}", flush=True)


@torch.no_grad()
def export(args) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_images = sorted(p for p in args.test_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}
    assert len(expected) == len(all_images) == 1000

    ckpt_sha = digest(args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    rgb_only = bool(ckpt.get("rgb_only", False))
    model = build_multimodal_mmgdino(args.weights, freeze_text_backbone=True, grad_ckpt=False, rgb_only_arch=rgb_only)
    model.load_state_dict(ckpt["model"], strict=True)
    model.cuda().eval()
    text_pack = build_prml12_text_inputs(args.weights, device="cuda")

    local_cfg = json.loads(args.local_config.read_text(encoding="utf-8")) if args.local_config else None
    edge_margin = 2.0

    dest = out_dir / "results.zip"
    staged = out_dir / ".results.zip.tmp"
    written = set()
    class_counts = Counter()
    high_conf_counts = Counter()
    empties = 0
    at_cap = 0
    tiles_total = 0
    t0 = monotonic()
    batch_size = max(1, args.batch)

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for start in range(0, len(all_images), batch_size):
            chunk = all_images[start : start + batch_size]
            triplets, shapes, tensors = [], [], []
            for p in chunk:
                rgb, ir, depth_2ch = read_three_modal_arrays(p, include_raw_int=False)
                triplets.append((rgb, ir, depth_2ch))
                shapes.append(rgb.shape[:2])
                tensors.append(pack_three_modal_mmgdino(rgb, ir, depth_2ch, args.img_h, args.img_w))

            base_preds = predict_batch(model, text_pack, tensors, shapes, max_det=args.max_det, conf_thr=args.conf)

            local_maps = [{} for _ in chunk]
            if local_cfg is not None:
                g = int(local_cfg["grid"])
                fw, fh = float(local_cfg["fw"]), float(local_cfg["fh"])
                p_rules = local_cfg["params"]
                tile_reqs = []
                for bi, ((h, w), base) in enumerate(zip(shapes, base_preds)):
                    if max(h, w) <= 1024:
                        continue
                    small = _box_area(base, h, w) < p_rules["small_area"]
                    req_tiles = sorted(set(_cell_index(base[small], h, w, g).tolist()))
                    rects = _tile_rects(h, w, g, fw, fh)
                    for tile in req_tiles:
                        tile_reqs.append((bi, int(tile), rects[int(tile)]))
                tiles_total += len(tile_reqs)

                for ts in range(0, len(tile_reqs), batch_size):
                    sub = tile_reqs[ts : ts + batch_size]
                    crops_t, crops_sh = [], []
                    for bi, _, (x0, y0, x1, y1) in sub:
                        rgb, ir, depth_2ch = triplets[bi]
                        crops_t.append(pack_three_modal_mmgdino(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], depth_2ch[y0:y1, x0:x1], args.img_h, args.img_w))
                        crops_sh.append((y1 - y0, x1 - x0))
                    tpreds = predict_batch(model, text_pack, crops_t, crops_sh, max_det=args.max_det, conf_thr=args.conf)
                    for (bi, tile, (x0, y0, x1, y1)), boxes in zip(sub, tpreds):
                        h, w = shapes[bi]
                        if len(boxes):
                            boxes = boxes.copy()
                            boxes[:, :4] += [x0, y0, x0, y0]
                            safe = (
                                ((x0 == 0) | (boxes[:, 0] >= x0 + edge_margin))
                                & ((y0 == 0) | (boxes[:, 1] >= y0 + edge_margin))
                                & ((x1 == w) | (boxes[:, 2] <= x1 - edge_margin))
                                & ((y1 == h) | (boxes[:, 3] <= y1 - edge_margin))
                            )
                            boxes = boxes[safe & (_cell_index(boxes, h, w, g) == tile)]
                        local_maps[bi][tile] = boxes

            for bi, p in enumerate(chunk):
                name = f"{p.stem}.txt"
                assert name in expected and name not in written
                h, w = shapes[bi]
                if local_cfg is not None:
                    pred = fuse_local_tiles(base_preds[bi], local_maps[bi], h, w, int(local_cfg["grid"]), local_cfg["params"], max_det=args.max_det)
                else:
                    pred = base_preds[bi]

                if len(pred):
                    corners = np.clip(pred[:, :4] / np.array([w, h, w, h], dtype=np.float32), 0.0, 1.0)
                    xy = (corners[:, :2] + corners[:, 2:]) / 2.0
                    wh = corners[:, 2:] - corners[:, :2]
                    scores = np.clip(pred[:, 4], 0.0, 1.0)
                    keep = (wh > 0.0).all(axis=1)
                    values = np.column_stack((pred[:, 5], xy, wh, scores))[keep]
                else:
                    values = np.zeros((0, 6), dtype=np.float32)

                assert 0 <= len(values) <= args.max_det and np.isfinite(values).all()
                records = [f"{int(row[0])} " + " ".join(f"{val:.9g}" for val in row[1:]) for row in values]
                archive.writestr(name, "\n".join(records) + ("\n" if records else ""))
                written.add(name)
                class_counts.update(int(row[0]) for row in values)
                high_conf_counts.update(int(row[0]) for row in values if row[5] >= 0.25)
                empties += int(len(values) == 0)
                at_cap += int(len(values) == args.max_det)

            if (start + batch_size) % 200 < batch_size:
                print(f"Exported {min(start + batch_size, len(all_images))}/1000, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)

    assert written == expected
    with ZipFile(staged) as archive:
        assert set(archive.namelist()) == expected and len(archive.namelist()) == 1000 and archive.testzip() is None
    staged.replace(dest)

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "local_config": str(args.local_config) if args.local_config else None,
        "img_hw": [args.img_h, args.img_w],
        "zip": str(dest),
        "zip_sha256": digest(dest),
        "files": len(written),
        "empty_files": empties,
        "at_cap_files": at_cap,
        "tiles_evaluated": tiles_total,
        "elapsed_sec": round(monotonic() - t0, 1),
        "boxes_total": int(sum(class_counts.values())),
        "boxes_ge_025_by_class": {CLASS_NAMES[c]: int(high_conf_counts.get(c, 0)) for c in range(len(CLASS_NAMES))},
    }
    (out_dir / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--name", type=str, required=True)
    tr.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    tr.add_argument("--train-list", type=Path, default=DEFAULT_TRAIN_LIST)
    tr.add_argument("--val-list", type=Path, default=DEFAULT_VAL_LIST)
    tr.add_argument("--full-data", action="store_true")
    tr.add_argument("--label-dir", type=Path, default=None)
    tr.add_argument("--extra-list", type=Path, default=None)
    tr.add_argument("--extra-label-dir", type=Path, default=None)
    tr.add_argument("--test-cp-json", type=Path, default=None)
    tr.add_argument("--jpg-weight", type=float, default=2.0)
    tr.add_argument("--rare-rfs", action="store_true")
    tr.add_argument("--dedup-gt-iou", type=float, default=0.90)
    tr.add_argument("--copypaste-prob", type=float, default=0.35)
    tr.add_argument("--close-copypaste-epochs", type=int, default=3)
    tr.add_argument("--zoom-crop-prob", type=float, default=0.35)
    tr.add_argument("--close-mosaic-epochs", type=int, default=2)
    tr.add_argument("--modality-drop-prob", type=float, default=0.05)
    tr.add_argument("--multi-scale", action="store_true")
    tr.add_argument("--img-h", type=int, default=736)
    tr.add_argument("--img-w", type=int, default=1312)
    tr.add_argument("--epochs", type=int, default=12)
    tr.add_argument("--swa-epochs", type=int, default=3)
    tr.add_argument("--batch", type=int, default=2)
    tr.add_argument("--grad-accum", type=int, default=3)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--lr-backbone", type=float, default=2e-5)
    tr.add_argument("--lr-aux", type=float, default=1.5e-4)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--warmup-epochs", type=float, default=0.5)
    tr.add_argument("--grad-clip", type=float, default=0.1)
    tr.add_argument("--ema-decay", type=float, default=0.999)
    tr.add_argument("--max-det", type=int, default=100)
    tr.add_argument("--seed", type=int, default=20261210)
    tr.add_argument("--grad-ckpt", action="store_true", default=True)
    tr.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    tr.add_argument("--unfreeze-text", action="store_true")
    tr.add_argument("--rgb-only", action="store_true")
    tr.add_argument("--skip-ep0-eval", action="store_true")
    tr.add_argument("--max-steps", type=int, default=0)

    ex = sub.add_parser("export")
    ex.add_argument("--checkpoint", type=Path, required=True)
    ex.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ex.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ex.add_argument("--output-dir", type=Path, required=True)
    ex.add_argument("--local-config", type=Path, default=None)
    ex.add_argument("--img-h", type=int, default=736)
    ex.add_argument("--img-w", type=int, default=1312)
    ex.add_argument("--batch", type=int, default=4)
    ex.add_argument("--max-det", type=int, default=100)
    ex.add_argument("--conf", type=float, default=0.001)

    return ap.parse_args()


def main():
    args = parse_args()
    if args.stage == "train":
        train(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
