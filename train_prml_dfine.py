"""Train and export a single-model RGB D-FINE-XLarge baseline on the grouped PRML split."""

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
from transformers import DFineForObjectDetection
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

# Semantic mapping from COCO-80 class indices to PRML-12 indices for head warm-starting.
COCO_WARM_MAP = {
    0: [0],                      # person -> person
    1: [8],                      # boat -> boat
    2: [14, 15, 16, 17, 18, 19], # animal -> bird, cat, dog, horse, sheep, cow
    3: [13, 56],                 # seat -> bench, chair
    4: [11],                     # sign -> stop sign
    5: [1],                      # bicycle -> bicycle
    6: [2],                      # car -> car
    7: [32],                     # ball -> sports ball
    8: [9],                      # light -> traffic light
}

VALIDATOR_STUB = type("MatchSettings", (), {"iouv": torch.linspace(0.5, 0.95, 10)})()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yolo_labels(img_path: Path):
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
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


def random_crop_xyxy(img, cls, xyxy):
    """Aspect-preserving random crop that retains at least one object cleanly."""
    h, w = img.shape[:2]
    if len(cls) == 0:
        return img, cls, xyxy
    for _ in range(8):
        scale = random.uniform(0.60, 0.98)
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
            crop = img[y0:y1, x0:x1]
            out_xyxy = np.stack([nx1[keep] / cw, ny1[keep] / ch, nx2[keep] / cw, ny2[keep] / ch], axis=1)
            return crop, cls[keep], np.clip(out_xyxy, 0.0, 1.0)
    return img, cls, xyxy


def color_jitter(img):
    out = img.astype(np.float32)
    alpha = random.uniform(0.80, 1.20)
    beta = random.uniform(-18.0, 18.0)
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out


class PRMLRGBDataset(Dataset):
    def __init__(self, list_path: Path, img_h: int, img_w: int, train: bool):
        self.paths = [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.img_h = img_h
        self.img_w = img_w
        self.train = train
        self.strong_aug = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]
        cls, xyxy = load_yolo_labels(p)

        if self.train:
            if self.strong_aug and random.random() < 0.70:
                rgb, cls, xyxy = random_crop_xyxy(rgb, cls, xyxy)
            if random.random() < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                if len(xyxy):
                    xyxy = np.stack([1.0 - xyxy[:, 2], xyxy[:, 1], 1.0 - xyxy[:, 0], xyxy[:, 3]], axis=1)
            if self.strong_aug and random.random() < 0.50:
                rgb = color_jitter(rgb)

        resized = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0)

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


class TestRGBDataset(Dataset):
    def __init__(self, paths, img_h: int, img_w: int):
        self.paths = paths
        self.img_h = img_h
        self.img_w = img_w

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0)
        return tensor, p.stem


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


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


def warm_start_coco_heads(model, weights_dir: Path) -> None:
    """Initialize matched PRML-12 classification head rows from pretrained COCO-80 weights."""
    from safetensors.torch import load_file

    ckpt = load_file(str(weights_dir / "model.safetensors"))
    prior_bias = -math.log((1.0 - 0.01) / 0.01)
    msd = model.state_dict()
    copied = 0
    for key, tensor in msd.items():
        if key not in ckpt:
            continue
        src = ckpt[key]
        if src.shape == tensor.shape:
            continue
        if src.shape[0] == 80 and tensor.shape[0] == len(CLASS_NAMES):
            with torch.no_grad():
                if tensor.ndim == 1:
                    tensor.fill_(prior_bias)
                for dst_c, src_cs in COCO_WARM_MAP.items():
                    tensor[dst_c].copy_(src[src_cs].mean(dim=0))
            copied += 1
        elif src.shape[0] == 81 and tensor.shape[0] == len(CLASS_NAMES) + 1:
            with torch.no_grad():
                for dst_c, src_cs in COCO_WARM_MAP.items():
                    tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                tensor[-1].copy_(src[-1])
            copied += 1
    print(f"Warm-started {copied} classification head tensors from COCO-80 semantic mapping.", flush=True)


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


def train(args) -> None:
    prepare_split()
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)

    run_dir = ROOT / "runs" / args.name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    resolved = {
        "purpose": "Single-model RGB D-FINE-XLarge baseline on grouped PRML split",
        "pretrained_weights": str(args.weights.resolve()),
        "train_list": str(args.train_list.resolve()),
        "val_list": str(args.val_list.resolve()),
        "img_hw": [args.img_h, args.img_w],
        "epochs": args.epochs,
        "batch_size": args.batch,
        "lr_backbone": args.lr_backbone,
        "lr_head": args.lr_head,
        "weight_decay": args.weight_decay,
        "grad_clip_norm": args.grad_clip_norm,
        "ema_decay": args.ema_decay,
        "close_aug_epochs": args.close_aug_epochs,
        "max_det": args.max_det,
        "seed": args.seed,
    }
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    train_ds = PRMLRGBDataset(args.train_list, args.img_h, args.img_w, train=True)
    val_ds = PRMLRGBDataset(args.val_list, args.img_h, args.img_w, train=False)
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

    model = DFineForObjectDetection.from_pretrained(
        str(args.weights), num_labels=len(CLASS_NAMES), ignore_mismatched_sizes=True, local_files_only=True
    ).cuda()
    model.config.eval_size = None
    model.config.anchor_image_size = None
    warm_start_coco_heads(model, args.weights)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay)

    ev0 = evaluate(model, val_loader, max_det=args.max_det)
    print(
        f"Ep 00 (zero-shot warm-start) | mAP50-95={ev0['all']['mAP50-95']:.5f} "
        f"(50={ev0['all']['mAP50']:.4f}, 75={ev0['all']['mAP75']:.4f}) | "
        f"PNG={ev0['png_1080p']['mAP50-95']:.5f} JPG={ev0['jpg_360p']['mAP50-95']:.5f}",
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
                "epoch_sec",
            ]
        )

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        train_ds.strong_aug = epoch <= (args.epochs - args.close_aug_epochs)
        model.train()
        loss_sum = 0.0
        gnorm_sum = 0.0
        for imgs, targets in train_loader:
            imgs = imgs.cuda(non_blocking=True)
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
        ev = evaluate(ema.ema, val_loader, max_det=args.max_det)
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
                    round(dt, 1),
                ]
            )

        marker = ""
        if a["mAP50-95"] > best_map:
            best_map = a["mAP50-95"]
            torch.save(
                {"epoch": epoch, "mAP50-95": best_map, "model_state_dict": ema.ema.state_dict()},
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
            f"R={a['recall@0.25']:.3f} tiny={a['tiny_matched']} | {dt:.1f}s{marker}",
            flush=True,
        )


@torch.no_grad()
def export(args) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_images = sorted(p for p in args.test_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}
    assert len(expected) == len(all_images) == 1000, f"Unexpected test image count: {len(all_images)}"

    ckpt_sha = digest(args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DFineForObjectDetection.from_pretrained(
        str(args.weights), num_labels=len(CLASS_NAMES), ignore_mismatched_sizes=True, local_files_only=True
    )
    model.config.eval_size = None
    model.config.anchor_image_size = None
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.cuda().eval()

    loader = DataLoader(
        TestRGBDataset(all_images, args.img_h, args.img_w),
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    t0 = monotonic()
    written = set()
    class_counts = Counter()
    high_conf_counts = Counter()
    empties = 0
    at_cap = 0

    staged = out_dir / "results.zip.tmp"
    dest = out_dir / "results.zip"
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for imgs, stems in loader:
            imgs = imgs.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=imgs)
            probs = out.logits.float().sigmoid()
            pred_boxes = out.pred_boxes.float()

            bsz, _, num_c = probs.shape
            for b in range(bsz):
                name = f"{stems[b]}.txt"
                assert name in expected and name not in written
                flat_scores = probs[b].reshape(-1)
                topk_scores, topk_idx = torch.topk(flat_scores, k=min(args.max_det, flat_scores.numel()))
                q_idx = topk_idx // num_c
                c_idx = topk_idx % num_c
                cx, cy, bw, bh = pred_boxes[b][q_idx].unbind(-1)

                x1 = torch.clamp(cx - 0.5 * bw, 0.0, 1.0)
                y1 = torch.clamp(cy - 0.5 * bh, 0.0, 1.0)
                x2 = torch.clamp(cx + 0.5 * bw, 0.0, 1.0)
                y2 = torch.clamp(cy + 0.5 * bh, 0.0, 1.0)
                nw = x2 - x1
                nh = y2 - y1
                ncx = 0.5 * (x1 + x2)
                ncy = 0.5 * (y1 + y2)

                keep = (nw > 0.0) & (nh > 0.0) & (topk_scores >= args.conf)
                values = torch.stack(
                    [c_idx[keep].float(), ncx[keep], ncy[keep], nw[keep], nh[keep], topk_scores[keep]], dim=-1
                ).cpu().numpy()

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

    assert written == expected
    with ZipFile(staged) as archive:
        assert set(archive.namelist()) == expected and len(archive.namelist()) == 1000 and archive.testzip() is None
    staged.replace(dest)

    report = {
        "candidate": f"full_{args.img_h}x{args.img_w}",
        "model": "D-FINE-XLarge-obj2coco (RGB single-model)",
        "best_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_sha256": ckpt_sha,
        "options": {"img_hw": [args.img_h, args.img_w], "batch": args.batch, "conf": args.conf, "max_det": args.max_det},
        "files": len(written),
        "empty_files": empties,
        "images_at_box_cap": at_cap,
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

    p_train = sub.add_parser("train", help="Train D-FINE-XLarge RGB baseline.")
    p_train.add_argument("--name", required=True, help="Run directory name under runs/ (YYYYMMDD_<purpose>).")
    p_train.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Local pretrained D-FINE directory.")
    p_train.add_argument("--train-list", type=Path, default=DEFAULT_TRAIN_LIST)
    p_train.add_argument("--val-list", type=Path, default=DEFAULT_VAL_LIST)
    p_train.add_argument("--img-h", type=int, default=704)
    p_train.add_argument("--img-w", type=int, default=1280)
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--batch", type=int, default=8)
    p_train.add_argument("--workers", type=int, default=6)
    p_train.add_argument("--lr-backbone", type=float, default=2e-5)
    p_train.add_argument("--lr-head", type=float, default=2e-4)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--grad-clip-norm", type=float, default=5.0)
    p_train.add_argument("--ema-decay", type=float, default=0.995)
    p_train.add_argument("--close-aug-epochs", type=int, default=4)
    p_train.add_argument("--max-det", type=int, default=100)
    p_train.add_argument("--seed", type=int, default=SEED)

    p_exp = sub.add_parser("export", help="Export verified Test1000 results.zip.")
    p_exp.add_argument("--checkpoint", type=Path, required=True, help="Trained best.pt checkpoint.")
    p_exp.add_argument("--output-dir", type=Path, required=True, help="Output directory for results.zip and export.json.")
    p_exp.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Local pretrained D-FINE config directory.")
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
