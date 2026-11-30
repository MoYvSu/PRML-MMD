"""Train, ablate, and export a unified three-modal D-FINE-XLarge single model.

Supports:
- arch="zeroconv" (15.5M aux pyramid) and arch="midfusion" (pretrained IR copy + tiny depth stem + stride-8 mid-fusion)
- multi-scale 16:9 training, JPG domain weighting, SWA weight averaging
- 1,600/400 validation split or full 2,000-image training, plus optional pseudo-labeled extra images
- single-pass or configurable local-view tiling Test1000 submission export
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
from torch.utils.data import DataLoader, Dataset
import yaml

from multimodal_config import ROOT
from prml.data_split import SEED, prepare_split
from prml.multimodal_dfine import build_multimodal_dfine, read_three_modal_arrays
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou


DEFAULT_WEIGHTS = ROOT.parent / "weights/dfine-xlarge-obj2coco"
DEFAULT_TRAIN_LIST = ROOT / "data/splits/grouped_80_20_s20261120/train.txt"
DEFAULT_VAL_LIST = ROOT / "data/splits/grouped_80_20_s20261120/val.txt"
DEFAULT_TEST_DIR = ROOT / "data/Test1000/visible"

CLASS_NAMES = [
    "person",
    "boat",
    "animal",
    "seat",
    "sign",
    "bicycle",
    "car",
    "ball",
    "light",
    "garbage can",
    "uav",
    "tricycle",
]

COCO_WARM_MAP = {
    0: [0],
    1: [8],
    2: [14, 15, 16, 17, 18, 19],
    3: [13, 56],
    4: [11],
    5: [1],
    6: [2],
    7: [32],
    8: [9],
}

MULTI_SCALE_HW = [
    (640, 1152),
    (704, 1280),
    (768, 1376),
    (800, 1440),
]

VALIDATOR_STUB = type("MatchSettings", (), {"iouv": torch.linspace(0.5, 0.95, 10)})()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yolo_labels(img_path: Path, label_dir: Path | None = None):
    lbl = (label_dir / f"{img_path.stem}.txt") if label_dir is not None else (img_path.parent.parent / "labels" / f"{img_path.stem}.txt")
    if not lbl.exists():
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    txt = lbl.read_text(encoding="utf-8").strip()
    if not txt:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    rows = np.loadtxt(lbl, dtype=np.float32, ndmin=2)
    cls = rows[:, 0].astype(np.int64)
    cxcywh = rows[:, 1:5].astype(np.float32)
    x1 = np.clip(cxcywh[:, 0] - cxcywh[:, 2] / 2, 0.0, 1.0)
    y1 = np.clip(cxcywh[:, 1] - cxcywh[:, 3] / 2, 0.0, 1.0)
    x2 = np.clip(cxcywh[:, 0] + cxcywh[:, 2] / 2, 0.0, 1.0)
    y2 = np.clip(cxcywh[:, 1] + cxcywh[:, 3] / 2, 0.0, 1.0)
    valid = (x2 - x1 > 1e-4) & (y2 - y1 > 1e-4)
    return cls[valid], np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1)


def sync_random_crop(rgb, ir, depth_2ch, cls, xyxy, min_scale=0.60):
    h, w = rgb.shape[:2]
    if len(cls) == 0:
        return rgb, ir, depth_2ch, cls, xyxy
    for _ in range(8):
        scale = random.uniform(min_scale, 0.98)
        ch, cw = int(round(h * scale)), int(round(w * scale))
        x0 = random.randint(0, max(0, w - cw))
        y0 = random.randint(0, max(0, h - ch))
        x1, y1 = x0 + cw, y0 + ch
        px = xyxy * np.array([w, h, w, h], dtype=np.float32)
        orig_area = np.maximum((px[:, 2] - px[:, 0]) * (px[:, 3] - px[:, 1]), 1.0)
        nx1 = np.clip(px[:, 0], x0, x1) - x0
        ny1 = np.clip(px[:, 1], y0, y1) - y0
        nx2 = np.clip(px[:, 2], x0, x1) - x0
        ny2 = np.clip(px[:, 3], y0, y1) - y0
        nw = np.maximum(0.0, nx2 - nx1)
        nh = np.maximum(0.0, ny2 - ny1)
        keep = (nw >= 4.0) & (nh >= 4.0) & ((nw * nh) / orig_area >= 0.35)
        if keep.any():
            out_xyxy = np.stack([nx1[keep] / cw, ny1[keep] / ch, nx2[keep] / cw, ny2[keep] / ch], axis=1)
            return (
                rgb[y0:y1, x0:x1],
                ir[y0:y1, x0:x1],
                depth_2ch[y0:y1, x0:x1],
                cls[keep],
                np.clip(out_xyxy, 0.0, 1.0),
            )
    return rgb, ir, depth_2ch, cls, xyxy


def jitter_rgb(rgb: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32)
    alpha = random.uniform(0.70, 1.22)
    beta = random.uniform(-20.0, 18.0)
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out


def jitter_ir(ir: np.ndarray) -> np.ndarray:
    out = ir.astype(np.float32)
    alpha = random.uniform(0.88, 1.12)
    beta = random.uniform(-10.0, 10.0)
    return np.clip(out * alpha + beta, 0, 255).astype(np.uint8)


def pack_three_modal_tensor(rgb, ir, depth_2ch, img_h: int, img_w: int) -> torch.Tensor:
    rgb_r = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    ir_r = cv2.resize(ir, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(depth_2ch[:, :, 0], (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    dval_r = cv2.resize(depth_2ch[:, :, 1], (img_w, img_h), interpolation=cv2.INTER_LINEAR) * (mask_r > 0.5)
    return torch.cat(
        [
            torch.from_numpy(rgb_r).permute(2, 0, 1).float().div_(255.0),
            torch.from_numpy(ir_r).permute(2, 0, 1).float().div_(255.0),
            torch.stack([torch.from_numpy(mask_r).float(), torch.from_numpy(dval_r).float()], dim=0),
        ],
        dim=0,
    )


class PRMLThreeModalDataset(Dataset):
    def __init__(
        self,
        items: list[tuple[Path, Path | None]],
        img_h: int,
        img_w: int,
        train: bool,
        ablation: str = "full",
    ):
        self.items = items
        self.img_h = img_h
        self.img_w = img_w
        self.train = train
        self.ablation = ablation
        self.min_crop_scale = 0.60
        self.p_crop = 0.70

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, label_dir = self.items[idx]
        rgb, ir, depth_2ch = read_three_modal_arrays(p)
        orig_h, orig_w = rgb.shape[:2]
        cls, xyxy = load_yolo_labels(p, label_dir=label_dir)

        if self.train:
            if random.random() < self.p_crop:
                rgb, ir, depth_2ch, cls, xyxy = sync_random_crop(
                    rgb, ir, depth_2ch, cls, xyxy, min_scale=self.min_crop_scale
                )
            if random.random() < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                ir = np.ascontiguousarray(ir[:, ::-1])
                depth_2ch = np.ascontiguousarray(depth_2ch[:, ::-1])
                if len(xyxy):
                    xyxy = np.stack([1.0 - xyxy[:, 2], xyxy[:, 1], 1.0 - xyxy[:, 0], xyxy[:, 3]], axis=1)
            if random.random() < 0.55:
                rgb = jitter_rgb(rgb)
            if random.random() < 0.35:
                ir = jitter_ir(ir)

        tensor = pack_three_modal_tensor(rgb, ir, depth_2ch, self.img_h, self.img_w)

        if self.train:
            if random.random() < 0.10:
                tensor[3:6].zero_()
            if random.random() < 0.15:
                tensor[6:8].zero_()
        else:
            if self.ablation in ("no_ir", "rgb_only"):
                tensor[3:6].zero_()
            if self.ablation in ("no_depth", "rgb_only"):
                tensor[6:8].zero_()

        if len(xyxy):
            cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
            cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
            bw = xyxy[:, 2] - xyxy[:, 0]
            bh = xyxy[:, 3] - xyxy[:, 1]
            cxcywh = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
        else:
            cxcywh = np.zeros((0, 4), dtype=np.float32)

        target = {
            "class_labels": torch.from_numpy(cls.copy()).long(),
            "boxes": torch.from_numpy(cxcywh),
            "orig_size": (orig_h, orig_w),
            "gt_xyxy_px": (
                xyxy * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
                if len(xyxy)
                else np.zeros((0, 4), dtype=np.float32)
            ),
            "gt_tiny": (
                ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001)
                if len(xyxy)
                else np.zeros((0,), dtype=bool)
            ),
            "ext": p.suffix.lower(),
            "path": str(p),
        }
        return tensor, target


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


def resize_batch_multimodal(imgs: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Resize an 8-channel batch to target_hw while preserving sharp binary depth validity masks."""
    if tuple(imgs.shape[-2:]) == target_hw:
        return imgs
    rgb_ir = torch.nn.functional.interpolate(imgs[:, 0:6], size=target_hw, mode="bilinear", align_corners=False)
    mask = torch.nn.functional.interpolate(imgs[:, 6:7], size=target_hw, mode="nearest")
    dval = torch.nn.functional.interpolate(imgs[:, 7:8], size=target_hw, mode="bilinear", align_corners=False) * (mask > 0.5)
    return torch.cat([rgb_ir, mask, dval], dim=1)


class ModelEMA:
    def __init__(self, model, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 50.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def average_state_dicts(state_dicts: list[dict]) -> dict:
    avg = {}
    n = float(len(state_dicts))
    for k, v0 in state_dicts[0].items():
        if v0.is_floating_point():
            acc = v0.detach().float().clone()
            for sd in state_dicts[1:]:
                acc.add_(sd[k].detach().float())
            avg[k] = (acc / n).to(v0.dtype)
        else:
            avg[k] = v0.detach().clone()
    return avg


def compute_metrics(records, subset_filter=None):
    tp_list, conf_list, pcls_list, tcls_list = [], [], [], []
    matched = tiny_matched = tiny_targets = total_targets = fps = images = 0
    for rec in records:
        if subset_filter is not None and not subset_filter(rec):
            continue
        images += 1
        gt = rec["gt"]
        gt_cls = rec["gt_cls"]
        tiny = rec["tiny"]
        pred = rec["pred"]
        total_targets += len(gt)
        tiny_targets += int(tiny.sum())
        if len(pred) == 0:
            tp = np.zeros((0, 10), dtype=bool)
            conf = np.zeros((0,), dtype=np.float32)
            pcls = np.zeros((0,), dtype=np.float32)
        else:
            iou = box_iou(torch.from_numpy(gt), torch.from_numpy(pred[:, :4]))
            tp = BaseValidator.match_predictions(
                VALIDATOR_STUB, torch.from_numpy(pred[:, 5]), torch.from_numpy(gt_cls), iou
            ).numpy()
            conf = pred[:, 4]
            pcls = pred[:, 5]
            iou_np = iou.numpy()
            used = np.zeros(len(gt), dtype=bool)
            hc = conf >= 0.25
            for idx in np.flatnonzero(hc):
                avail = (gt_cls == pcls[idx]) & ~used & (iou_np[:, idx] >= 0.50)
                if avail.any():
                    used[np.where(avail, iou_np[:, idx], -1).argmax()] = True
            matched += int(used.sum())
            tiny_matched += int((used & tiny).sum())
            fps += int(hc.sum() - used.sum())
        tp_list.append(tp)
        conf_list.append(conf)
        pcls_list.append(pcls)
        tcls_list.append(gt_cls)

    tp_all = np.concatenate(tp_list, axis=0)
    conf_all = np.concatenate(conf_list, axis=0)
    pcls_all = np.concatenate(pcls_list, axis=0)
    tcls_all = np.concatenate(tcls_list, axis=0)
    ap_res = ap_per_class(tp_all, conf_all, pcls_all, tcls_all, plot=False)
    ap, ap_class = ap_res[5], ap_res[6]
    per_class = {
        CLASS_NAMES[int(c)]: {
            "instances": int((tcls_all == c).sum()),
            "mAP50": round(float(ap[i, 0]), 5),
            "mAP75": round(float(ap[i, 5]), 5),
            "mAP50-95": round(float(ap[i].mean()), 5),
        }
        for i, c in enumerate(ap_class)
    }
    return {
        "images": images,
        "targets": total_targets,
        "mAP50-95": round(float(ap.mean()), 5),
        "mAP50": round(float(ap[:, 0].mean()), 5),
        "mAP75": round(float(ap[:, 5].mean()), 5),
        "matched@0.25": matched,
        "recall@0.25": round(matched / max(1, total_targets), 4),
        "tiny_matched": f"{tiny_matched}/{tiny_targets}",
        "fps@0.25": fps,
        "per_class": per_class,
    }


@torch.no_grad()
def predict_batch(model, tensors: list[torch.Tensor], orig_shapes: list[tuple[int, int]], max_det: int = 100, conf_thr: float = 0.001):
    batch = torch.stack(tensors, dim=0).cuda(non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(pixel_values=batch)
    probs = out.logits.float().sigmoid()
    pred_boxes = out.pred_boxes.float()
    bsz, _, num_c = probs.shape
    results = []
    for b in range(bsz):
        orig_h, orig_w = orig_shapes[b]
        flat_scores = probs[b].reshape(-1)
        topk_scores, topk_idx = torch.topk(flat_scores, k=min(max_det, flat_scores.numel()))
        q_idx = topk_idx // num_c
        c_idx = topk_idx % num_c
        cx, cy, bw, bh = pred_boxes[b][q_idx].unbind(-1)
        x1 = torch.clamp((cx - 0.5 * bw) * orig_w, 0.0, float(orig_w))
        y1 = torch.clamp((cy - 0.5 * bh) * orig_h, 0.0, float(orig_h))
        x2 = torch.clamp((cx + 0.5 * bw) * orig_w, 0.0, float(orig_w))
        y2 = torch.clamp((cy + 0.5 * bh) * orig_h, 0.0, float(orig_h))
        keep = (x2 > x1) & (y2 > y1) & (topk_scores >= conf_thr)
        arr = torch.stack([x1[keep], y1[keep], x2[keep], y2[keep], topk_scores[keep], c_idx[keep].float()], dim=-1).cpu().numpy()
        results.append(arr.astype(np.float32))
    return results


@torch.no_grad()
def evaluate(model, val_loader, max_det: int = 100, conf_thr: float = 0.001):
    model.eval()
    records = []
    for imgs, targets in val_loader:
        imgs = imgs.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=imgs)
        probs = out.logits.float().sigmoid()
        pred_boxes = out.pred_boxes.float()

        bsz, _, num_c = probs.shape
        for b in range(bsz):
            t = targets[b]
            orig_h, orig_w = t["orig_size"]
            flat_scores = probs[b].reshape(-1)
            topk_scores, topk_idx = torch.topk(flat_scores, k=min(max_det, flat_scores.numel()))
            q_idx = topk_idx // num_c
            c_idx = topk_idx % num_c
            cx, cy, bw, bh = pred_boxes[b][q_idx].unbind(-1)
            x1 = torch.clamp((cx - 0.5 * bw) * orig_w, 0.0, float(orig_w))
            y1 = torch.clamp((cy - 0.5 * bh) * orig_h, 0.0, float(orig_h))
            x2 = torch.clamp((cx + 0.5 * bw) * orig_w, 0.0, float(orig_w))
            y2 = torch.clamp((cy + 0.5 * bh) * orig_h, 0.0, float(orig_h))
            keep = (x2 > x1) & (y2 > y1) & (topk_scores >= conf_thr)
            pred = torch.stack(
                [x1[keep], y1[keep], x2[keep], y2[keep], topk_scores[keep], c_idx[keep].float()], dim=-1
            ).cpu().numpy()
            records.append(
                {
                    "path": t["path"],
                    "ext": t["ext"],
                    "gt": t["gt_xyxy_px"].astype(np.float32),
                    "gt_cls": t["class_labels"].numpy().astype(np.float32),
                    "tiny": t["gt_tiny"],
                    "pred": pred.astype(np.float32),
                }
            )

    return {
        "all": compute_metrics(records),
        "png_1080p": compute_metrics(records, lambda r: r["ext"] == ".png"),
        "jpg_360p": compute_metrics(records, lambda r: r["ext"] == ".jpg"),
    }


def _read_list(path: Path) -> list[Path]:
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_train_items(args) -> list[tuple[Path, Path | None]]:
    base_paths = _read_list(args.train_list)
    if args.full_data:
        base_paths = list(dict.fromkeys(base_paths + _read_list(args.val_list)))
    items: list[tuple[Path, Path | None]] = []
    jpg_extra = max(0, int(round(args.jpg_weight)) - 1)
    for p in base_paths:
        items.append((p, None))
        if jpg_extra > 0 and p.suffix.lower() == ".jpg":
            for _ in range(jpg_extra):
                items.append((p, None))
    if args.extra_list is not None:
        if args.extra_label_dir is None:
            raise ValueError("--extra-list requires --extra-label-dir")
        for p in _read_list(args.extra_list):
            items.append((p, args.extra_label_dir))
    return items


def train(args) -> None:
    prepare_split()
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)

    run_dir = ROOT / "runs" / args.name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    model = build_multimodal_dfine(args.weights, num_labels=len(CLASS_NAMES), warm_map=COCO_WARM_MAP, arch=args.arch).cuda()
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    ir_params_cnt = sum(
        p.numel() for n, p in model.named_parameters() if any(k in n for k in ("ir_embedder", "ir_stage1", "ir_stage2"))
    ) / 1e6
    new_params_cnt = sum(
        p.numel() for n, p in model.named_parameters() if any(k in n for k in ("aux_encoder", "fusions", "depth_stem", ".fusion."))
    ) / 1e6
    print(
        f"3-modal D-FINE ({args.arch}): total={total_params:.2f}M, pretrained_ir={ir_params_cnt:.2f}M, scratch_fusion={new_params_cnt:.2f}M",
        flush=True,
    )

    train_items = build_train_items(args)
    val_items = [(p, None) for p in _read_list(args.val_list)]
    print(f"Training samples: {len(train_items)} (full_data={args.full_data}, jpg_weight={args.jpg_weight}, extra={args.extra_list is not None})", flush=True)

    resolved = {
        "purpose": f"Unified three-modal D-FINE-XLarge ({args.arch})",
        "arch": args.arch,
        "pretrained_weights": str(args.weights.resolve()),
        "full_data": args.full_data,
        "jpg_weight": args.jpg_weight,
        "multi_scale": args.multi_scale,
        "swa_epochs": args.swa_epochs,
        "extra_list": str(args.extra_list) if args.extra_list else None,
        "extra_label_dir": str(args.extra_label_dir) if args.extra_label_dir else None,
        "img_hw": [args.img_h, args.img_w],
        "epochs": args.epochs,
        "batch_size": args.batch,
        "lr_backbone": args.lr_backbone,
        "lr_ir": args.lr_ir,
        "lr_head": args.lr_head,
        "lr_aux": args.lr_aux,
        "weight_decay": args.weight_decay,
        "grad_clip_norm": args.grad_clip_norm,
        "ema_decay": args.ema_decay,
        "max_det": args.max_det,
        "seed": args.seed,
        "train_samples": len(train_items),
        "total_params_m": round(total_params, 2),
        "pretrained_ir_params_m": round(ir_params_cnt, 2),
        "scratch_fusion_params_m": round(new_params_cnt, 2),
    }
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    # Always prepare base dataset at the largest scale when multi-scale is enabled so downsampling stays crisp.
    load_h = max(args.img_h, max(hw[0] for hw in MULTI_SCALE_HW)) if args.multi_scale else args.img_h
    load_w = max(args.img_w, max(hw[1] for hw in MULTI_SCALE_HW)) if args.multi_scale else args.img_w

    train_ds = PRMLThreeModalDataset(train_items, load_h, load_w, train=True)
    val_ds = PRMLThreeModalDataset(val_items, args.img_h, args.img_w, train=False, ablation="full")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    rgb_backbone_params, ir_pretrained_params, scratch_aux_params, head_params = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("aux_encoder", "fusions", "depth_stem", ".fusion.")):
            scratch_aux_params.append(p)
        elif any(k in name for k in ("ir_embedder", "ir_stage1", "ir_stage2")):
            ir_pretrained_params.append(p)
        elif "rgb_backbone" in name or "rgb_encoder" in name:
            rgb_backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = [
        {"params": rgb_backbone_params, "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr_head},
        {"params": scratch_aux_params, "lr": args.lr_aux},
    ]
    if ir_pretrained_params:
        param_groups.append({"params": ir_pretrained_params, "lr": args.lr_ir})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay)

    if not args.full_data:
        ev0 = evaluate(model, val_loader, max_det=args.max_det)
        print(
            f"Ep 00 (Zero-Conv identity check) | mAP50-95={ev0['all']['mAP50-95']:.5f} "
            f"(50={ev0['all']['mAP50']:.4f}, 75={ev0['all']['mAP75']:.4f}) | "
            f"aux_energy={model.model.backbone.injection_energies()}",
            flush=True,
        )

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                "epoch",
                "train_loss",
                "grad_norm",
                "mAP50-95",
                "mAP50",
                "mAP75",
                "png_mAP50-95",
                "jpg_mAP50-95",
                "recall@0.25",
                "tiny_matched",
                "aux_energy_s2",
                "aux_energy_s3",
                "aux_energy_s4",
                "epoch_sec",
            ]
        )

    best_map = -1.0
    best_eval = None
    swa_states: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        if epoch > args.epochs - 2:
            train_ds.min_crop_scale = 0.78
            train_ds.p_crop = 0.40
        else:
            train_ds.min_crop_scale = 0.60
            train_ds.p_crop = 0.70

        model.train()
        loss_sum = 0.0
        gnorm_sum = 0.0
        for imgs, targets in train_loader:
            imgs = imgs.cuda(non_blocking=True)
            if args.multi_scale:
                target_hw = (args.img_h, args.img_w) if epoch > args.epochs - 2 else random.choice(MULTI_SCALE_HW)
                imgs = resize_batch_multimodal(imgs, target_hw)
            labels = [
                {"class_labels": t["class_labels"].cuda(non_blocking=True), "boxes": t["boxes"].cuda(non_blocking=True)}
                for t in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=imgs, labels=labels).loss
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
            optimizer.step()
            scheduler.step()
            ema.update(model)
            loss_sum += float(loss.detach())
            gnorm_sum += gnorm

        avg_loss = loss_sum / len(train_loader)
        avg_gnorm = gnorm_sum / len(train_loader)

        if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
            swa_states.append({k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()})

        if args.full_data:
            dt = monotonic() - t0
            energies = model.model.backbone.injection_energies()
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, round(avg_loss, 4), round(avg_gnorm, 2), "", "", "", "", "", "", "", energies[0], energies[1], energies[2], round(dt, 1)])
            print(f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} gn={avg_gnorm:.1f} | auxE={energies} | {dt:.1f}s", flush=True)
            if epoch == args.epochs:
                torch.save({"epoch": epoch, "arch": args.arch, "model_state_dict": ema.ema.state_dict()}, run_dir / "weights/last.pt")
        else:
            ev = evaluate(ema.ema, val_loader, max_det=args.max_det)
            energies = ema.ema.model.backbone.injection_energies()
            a, p, j = ev["all"], ev["png_1080p"], ev["jpg_360p"]
            dt = monotonic() - t0
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        epoch,
                        round(avg_loss, 4),
                        round(avg_gnorm, 2),
                        a["mAP50-95"],
                        a["mAP50"],
                        a["mAP75"],
                        p["mAP50-95"],
                        j["mAP50-95"],
                        a["recall@0.25"],
                        a["tiny_matched"],
                        energies[0],
                        energies[1],
                        energies[2],
                        round(dt, 1),
                    ]
                )
            marker = ""
            if a["mAP50-95"] > best_map:
                best_map = a["mAP50-95"]
                best_eval = ev
                torch.save(
                    {"epoch": epoch, "arch": args.arch, "mAP50-95": best_map, "model_state_dict": ema.ema.state_dict()},
                    run_dir / "weights/best.pt",
                )
                (run_dir / "best_eval.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
                with open(run_dir / "class_metrics.csv", "w", newline="", encoding="utf-8") as cf:
                    writer = csv.writer(cf)
                    writer.writerow(["Class", "Instances", "mAP50", "mAP75", "mAP50-95"])
                    for cname, cm in a["per_class"].items():
                        writer.writerow([cname, cm["instances"], cm["mAP50"], cm["mAP75"], cm["mAP50-95"]])
                marker = " *BEST*"
            print(
                f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} gn={avg_gnorm:.1f} | "
                f"mAP50-95={a['mAP50-95']:.5f} (50={a['mAP50']:.4f}, 75={a['mAP75']:.4f}) | "
                f"PNG={p['mAP50-95']:.5f} JPG={j['mAP50-95']:.5f} | "
                f"R={a['recall@0.25']:.3f} tiny={a['tiny_matched']} | auxE={energies} | {dt:.1f}s{marker}",
                flush=True,
            )

    if swa_states:
        swa_sd = average_state_dicts(swa_states)
        swa_path = run_dir / "weights/swa.pt"
        if args.full_data:
            torch.save({"epoch": args.epochs, "arch": args.arch, "swa_count": len(swa_states), "model_state_dict": swa_sd}, swa_path)
            print(f"Saved SWA checkpoint ({len(swa_states)} epochs averaged) -> {swa_path}", flush=True)
        else:
            ema.ema.load_state_dict(swa_sd, strict=True)
            ev_swa = evaluate(ema.ema, val_loader, max_det=args.max_det)
            sa = ev_swa["all"]
            torch.save(
                {"epoch": args.epochs, "arch": args.arch, "swa_count": len(swa_states), "mAP50-95": sa["mAP50-95"], "model_state_dict": swa_sd},
                swa_path,
            )
            (run_dir / "swa_eval.json").write_text(json.dumps(ev_swa, indent=2) + "\n", encoding="utf-8")
            print(
                f"SWA ({len(swa_states)} eps) | mAP50-95={sa['mAP50-95']:.5f} (50={sa['mAP50']:.4f}, 75={sa['mAP75']:.4f}) | "
                f"PNG={ev_swa['png_1080p']['mAP50-95']:.5f} JPG={ev_swa['jpg_360p']['mAP50-95']:.5f}",
                flush=True,
            )

    if not args.full_data:
        print(f"\n=== DONE! Best mAP50-95 = {best_map:.5f} ===", flush=True)
        if best_eval:
            for cname, cm in best_eval["all"]["per_class"].items():
                print(f"  {cname:12s} | mAP50={cm['mAP50']:.4f} | mAP75={cm['mAP75']:.4f} | mAP50-95={cm['mAP50-95']:.4f}")

        ckpt = torch.load(run_dir / "weights/best.pt", map_location="cpu", weights_only=False)
        ema.ema.load_state_dict(ckpt["model_state_dict"], strict=True)
        ablation_report = {}
        for mode in ("full", "no_ir", "no_depth", "rgb_only"):
            ab_ds = PRMLThreeModalDataset(val_items, args.img_h, args.img_w, train=False, ablation=mode)
            ab_loader = DataLoader(ab_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=collate_fn)
            ab_ev = evaluate(ema.ema, ab_loader, max_det=args.max_det)
            ablation_report[mode] = {
                "mAP50-95": ab_ev["all"]["mAP50-95"],
                "mAP50": ab_ev["all"]["mAP50"],
                "mAP75": ab_ev["all"]["mAP75"],
                "png_mAP50-95": ab_ev["png_1080p"]["mAP50-95"],
                "jpg_mAP50-95": ab_ev["jpg_360p"]["mAP50-95"],
                "tiny_matched": ab_ev["all"]["tiny_matched"],
            }
            print(f"  [ablation {mode:8s}] mAP50-95={ab_ev['all']['mAP50-95']:.5f} (50={ab_ev['all']['mAP50']:.4f}, 75={ab_ev['all']['mAP75']:.4f})", flush=True)
        (run_dir / "modality_ablation.json").write_text(json.dumps(ablation_report, indent=2) + "\n", encoding="utf-8")


def _box_area(boxes, h, w):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    return (boxes[:, 2:4] - boxes[:, :2]).prod(axis=1) / (h * w)


def _cell_index(boxes, h, w, g):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=int)
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2.0
    col = np.minimum(g - 1, (centers[:, 0] / (w / g)).astype(int))
    row = np.minimum(g - 1, (centers[:, 1] / (h / g)).astype(int))
    return col + g * row


def _tile_rects(h, w, g, fw, fh):
    tw, th = round(fw * w), round(fh * h)
    xs = [round(i * (w - tw) / (g - 1)) for i in range(g)]
    ys = [round(i * (h - th) / (g - 1)) for i in range(g)]
    return {c + g * r: (xs[c], ys[r], xs[c] + tw, ys[r] + th) for r in range(g) for c in range(g)}


def _overlap(left, right):
    if len(left) == 0 or len(right) == 0:
        return np.zeros((len(left), len(right)), dtype=np.float32)
    return box_iou(torch.from_numpy(left[:, :4]), torch.from_numpy(right[:, :4])).numpy()


def fuse_local_tiles(base, local_map, h, w, g, p, max_det=100):
    if not local_map or len(base) == 0:
        return base[:max_det]
    area = _box_area(base, h, w)
    cells = _cell_index(base, h, w, g)
    small = area < p["small_area"]
    scores = base[:, 4].copy()
    positions = base[:, :4].copy()
    extras = []
    for tile in sorted(set(cells[small].tolist())):
        loc = local_map.get(int(tile))
        if loc is None or len(loc) == 0:
            continue
        idx = np.flatnonzero(small & (cells == tile))
        iou = _overlap(base[idx], loc)
        same = base[idx, 5, None] == loc[None, :, 5]
        cands = np.argwhere(same & (iou >= p["match_iou"]) & (loc[None, :, 4] >= p["match_min_local_score"]))
        order = cands[np.argsort(-iou[cands[:, 0], cands[:, 1]], kind="stable")]
        used_b, used_l = set(), set()
        for li, ri in order:
            i = idx[li]
            if i in used_b or ri in used_l:
                continue
            used_b.add(i)
            used_l.add(ri)
            ls = loc[ri, 4]
            higher = ls > base[i, 4]
            if higher:
                scores[i] += p["score_boost_weight"] * (ls - base[i, 4])
            if higher or p.get("pos_mode", "higher") == "always":
                positions[i] += p["position_weight"] * (loc[ri, :4] - base[i, :4])
        if p["new_box_min_local_score"] <= 1.0:
            added = loc[(_box_area(loc, h, w) < p["new_box_area"]) & (loc[:, 4] >= p["new_box_min_local_score"])].copy()
            if len(added):
                exists = (_overlap(base, added) >= 0.35) & (base[:, 5, None] == added[None, :, 5])
                added = added[~exists.any(axis=0)]
                if len(added):
                    added[:, 4] *= p["new_box_score_scale"]
                    extras.append(added)
    out = base.copy()
    out[:, 4] = scores
    out[:, :4] = positions
    if extras:
        out = np.concatenate([out, *extras], axis=0)
    return out[np.argsort(-out[:, 4], kind="stable")[:max_det]]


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
    arch = args.arch or ckpt.get("arch", "zeroconv")
    model = build_multimodal_dfine(args.weights, num_labels=len(CLASS_NAMES), warm_map=None, arch=arch)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.cuda().eval()

    local_cfg = json.loads(args.local_config.read_text(encoding="utf-8")) if args.local_config else None
    edge_margin = 8

    t0 = monotonic()
    written = set()
    class_counts = Counter()
    high_conf_counts = Counter()
    empties = 0
    at_cap = 0
    tiles_total = 0

    staged = out_dir / "results.zip.tmp"
    dest = out_dir / "results.zip"
    batch_size = args.batch

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for start in range(0, len(all_images), batch_size):
            chunk = all_images[start : start + batch_size]
            triplets = [read_three_modal_arrays(p) for p in chunk]
            shapes = [t[0].shape[:2] for t in triplets]
            base_preds = predict_batch(
                model,
                [pack_three_modal_tensor(*t, args.img_h, args.img_w) for t in triplets],
                shapes,
                max_det=args.max_det,
                conf_thr=args.conf,
            )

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
                        crops_t.append(pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], depth_2ch[y0:y1, x0:x1], args.img_h, args.img_w))
                        crops_sh.append((y1 - y0, x1 - x0))
                    tpreds = predict_batch(model, crops_t, crops_sh, max_det=args.max_det, conf_thr=args.conf)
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
                if len(values):
                    assert ((values[:, 0] >= 0) & (values[:, 0] < len(CLASS_NAMES)) & (values[:, 0] % 1 == 0)).all()
                    assert ((values[:, 1:] >= 0.0) & (values[:, 1:] <= 1.0)).all()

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

    report = {
        "candidate": args.mode_name or (f"{arch}_local_{args.img_h}x{args.img_w}" if local_cfg else f"{arch}_{args.img_h}x{args.img_w}"),
        "arch": arch,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_sha256": ckpt_sha,
        "options": {"img_hw": [args.img_h, args.img_w], "batch": batch_size, "conf": args.conf, "max_det": args.max_det},
        "local_config": local_cfg,
        "files": len(written),
        "empty_files": empties,
        "images_at_box_cap": at_cap,
        "tiles_evaluated": tiles_total,
        "boxes": sum(class_counts.values()),
        "boxes_conf_ge_025": sum(high_conf_counts.values()),
        "category_box_counts": {str(k): v for k, v in sorted(class_counts.items())},
        "category_box_counts_conf_ge_025": {str(k): v for k, v in sorted(high_conf_counts.items())},
        "zip_bytes": dest.stat().st_size,
        "zip_sha256": digest(dest),
        "seconds": round(monotonic() - t0, 2),
    }
    (out_dir / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    p_train = sub.add_parser("train", help="Train unified three-modal D-FINE-XLarge.")
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--arch", choices=("zeroconv", "midfusion"), default="midfusion")
    p_train.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p_train.add_argument("--train-list", type=Path, default=DEFAULT_TRAIN_LIST)
    p_train.add_argument("--val-list", type=Path, default=DEFAULT_VAL_LIST)
    p_train.add_argument("--full-data", action="store_true", help="Train on all 2,000 Train2000 images.")
    p_train.add_argument("--jpg-weight", type=float, default=1.0, help="Repeat factor for .jpg domain samples.")
    p_train.add_argument("--multi-scale", action="store_true", help="Enable 16:9 multi-scale training.")
    p_train.add_argument("--swa-epochs", type=int, default=4, help="Average last N EMA epochs into weights/swa.pt.")
    p_train.add_argument("--extra-list", type=Path, help="Optional extra image list (e.g. pseudo-labeled Test1000).")
    p_train.add_argument("--extra-label-dir", type=Path, help="Label directory for --extra-list.")
    p_train.add_argument("--img-h", type=int, default=704)
    p_train.add_argument("--img-w", type=int, default=1280)
    p_train.add_argument("--epochs", type=int, default=18)
    p_train.add_argument("--batch", type=int, default=8)
    p_train.add_argument("--workers", type=int, default=6)
    p_train.add_argument("--lr-backbone", type=float, default=2e-5)
    p_train.add_argument("--lr-ir", type=float, default=5e-5)
    p_train.add_argument("--lr-head", type=float, default=2e-4)
    p_train.add_argument("--lr-aux", type=float, default=3e-4)
    p_train.add_argument("--weight-decay", type=float, default=2e-4)
    p_train.add_argument("--grad-clip-norm", type=float, default=5.0)
    p_train.add_argument("--ema-decay", type=float, default=0.995)
    p_train.add_argument("--max-det", type=int, default=100)
    p_train.add_argument("--seed", type=int, default=SEED)

    p_exp = sub.add_parser("export", help="Export verified Test1000 results.zip.")
    p_exp.add_argument("--checkpoint", type=Path, required=True)
    p_exp.add_argument("--output-dir", type=Path, required=True)
    p_exp.add_argument("--arch", choices=("zeroconv", "midfusion"))
    p_exp.add_argument("--local-config", type=Path, help="Optional JSON with grid/fw/fh/params for local-view fusion.")
    p_exp.add_argument("--mode-name", help="Optional submission candidate name.")
    p_exp.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p_exp.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    p_exp.add_argument("--img-h", type=int, default=704)
    p_exp.add_argument("--img-w", type=int, default=1280)
    p_exp.add_argument("--batch", type=int, default=8)
    p_exp.add_argument("--workers", type=int, default=6)
    p_exp.add_argument("--conf", type=float, default=0.001)
    p_exp.add_argument("--max-det", type=int, default=100)

    args = parser.parse_args()
    if args.stage == "train":
        train(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
