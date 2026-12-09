"""Train and export RGB RF-DETR-Large (2026, DINOv2 ViT-S) on PRML-MMD.

Uses the local cloned `tools/rf-detr` PyTorch model/criterion/postprocess directly
(zero heavy training dependencies) with:
- Native 16:9 multi-scale training (all scales exact multiples of 32 = patch_size * num_windows)
- 91-class COCO 1-indexed semantic warm-start for both decoder & two-stage encoder class heads
- Official DINOv2 layer-wise LR decay (`lr_vit_layer_decay=0.8`, `lr_component_decay=0.7`)
- Ramp-up EMA (`ema_decay=0.993, ema_tau=100`) + last-N epoch SWA weight averaging
- Exact PRML `BaseValidator.match_predictions` + `ap_per_class` evaluation & `local_g3_42x45` export
"""

import argparse
from collections import Counter
import copy
import csv
import dataclasses
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
from time import monotonic
import types
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

from multimodal_config import ROOT
from prml.data_split import SEED, prepare_split
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou


DEFAULT_RFDETR_REPO = ROOT.parent / "tools/rf-detr/src/rfdetr"
DEFAULT_WEIGHTS = ROOT.parent / "weights/rf-detr/rf-detr-large-2026.pth"
DEFAULT_TRAIN_LIST = ROOT / "data/splits/grouped_80_20_s20261120/train.txt"
DEFAULT_VAL_LIST = ROOT / "data/splits/grouped_80_20_s20261120/val.txt"
DEFAULT_TEST_DIR = ROOT / "data/Test1000/visible"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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

# Standard 91-class COCO (1-indexed) -> PRML 12-class semantic warm-start.
COCO91_WARM_MAP = {
    0: [1],                       # person -> person
    1: [9],                       # boat -> boat
    2: [16, 17, 18, 19, 20, 21],  # animal -> bird, cat, dog, horse, sheep, cow
    3: [15, 62],                  # seat -> bench, chair
    4: [13],                      # sign -> stop sign
    5: [2],                       # bicycle -> bicycle
    6: [3],                       # car -> car
    7: [37],                      # ball -> sports ball
    8: [10],                      # light -> traffic light
}

# All 16:9 scales are exact multiples of 32 (patch_size=16 * num_windows=2).
MULTI_SCALE_HW = [
    (640, 1152),
    (672, 1216),
    (704, 1280),
    (736, 1312),
    (768, 1376),
]

VALIDATOR_STUB = type("MatchSettings", (), {"iouv": torch.linspace(0.5, 0.95, 10)})()


def _bootstrap_rfdetr(repo_pkg_dir: Path = DEFAULT_RFDETR_REPO) -> None:
    """Register bare `rfdetr` package and scipy Hungarian shim without heavy deps."""
    if "rfdetr" not in sys.modules:
        rf_pkg = types.ModuleType("rfdetr")
        rf_pkg.__path__ = [str(repo_pkg_dir)]
        sys.modules["rfdetr"] = rf_pkg

    if "torch_linear_assignment" not in sys.modules:
        try:
            import torch_linear_assignment  # noqa: F401
        except ModuleNotFoundError:
            tla = types.ModuleType("torch_linear_assignment")

            def batch_linear_assignment(cost: torch.Tensor) -> torch.Tensor:
                dev = cost.device
                arr = cost.detach().float().cpu().numpy()
                bsz, nrows, _ = arr.shape
                out = np.full((bsz, nrows), -1, dtype=np.int64)
                for i in range(bsz):
                    r, c = linear_sum_assignment(arr[i])
                    out[i, r] = c
                return torch.from_numpy(out).to(dev)

            tla.batch_linear_assignment = batch_linear_assignment
            sys.modules["torch_linear_assignment"] = tla


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_rfdetr_args(
    shape: tuple[int, int] = (704, 1280),
    num_classes: int = 12,
    grad_ckpt: bool = False,
    lr: float = 1e-4,
    lr_encoder: float = 1.5e-4,
    lr_vit_layer_decay: float = 0.8,
    lr_component_decay: float = 0.7,
    weight_decay: float = 1e-4,
    group_detr: int = 13,
    num_select: int = 300,
    device: str = "cuda",
) -> SimpleNamespace:
    _bootstrap_rfdetr()
    from rfdetr.models._defaults import MODEL_DEFAULTS

    d = dataclasses.asdict(MODEL_DEFAULTS)
    # Note: build_model() sets output channels = args.num_classes + 1.
    # Passing num_classes - 1 yields exact 12 sigmoid channels (0..11) for PRML-12.
    d.update(
        {
            "device": device,
            "num_classes": num_classes - 1,
            "encoder": "dinov2_windowed_small",
            "vit_encoder_num_layers": 12,
            "pretrained_encoder": None,
            "window_block_indexes": [0, 1, 3, 4, 6, 7, 9, 10],
            "drop_path": 0.0,
            "freeze_encoder": False,
            "layer_norm": True,
            "rms_norm": False,
            "backbone_lora": False,
            "force_no_pretrain": True,
            "gradient_checkpointing": grad_ckpt,
            "pretrain_weights": "local",
            "dual_projector": False,
            "segmentation_head": False,
            "mask_downsample_ratio": 4,
            "aux_loss": True,
            "group_detr": group_detr,
            "two_stage": True,
            "lite_refpoint_refine": True,
            "bbox_reparam": True,
            "dec_layers": 4,
            "hidden_dim": 256,
            "dim_feedforward": 2048,
            "dropout": 0.0,
            "sa_nheads": 8,
            "ca_nheads": 16,
            "dec_n_points": 2,
            "patch_size": 16,
            "num_windows": 2,
            "projector_scale": ["P4"],
            "out_feature_indexes": [3, 6, 9, 12],
            "positional_encoding_size": 704 // 16,
            "num_queries": 300,
            "num_select": num_select,
            "cls_loss_coef": 1.0,
            "bbox_loss_coef": 5.0,
            "giou_loss_coef": 2.0,
            "set_cost_class": 2.0,
            "set_cost_bbox": 5.0,
            "set_cost_giou": 2.0,
            "focal_alpha": 0.25,
            "use_varifocal_loss": False,
            "use_position_supervised_loss": False,
            "ia_bce_loss": True,
            "shape": shape,
            "resolution": shape[0],
            "mask_point_sample_ratio": 16,
            "lr": lr,
            "lr_encoder": lr_encoder,
            "lr_vit_layer_decay": lr_vit_layer_decay,
            "lr_component_decay": lr_component_decay,
            "weight_decay": weight_decay,
        }
    )
    return SimpleNamespace(**d)


def _warm_start_linear(dst: nn.Linear, src_w: torch.Tensor, src_b: torch.Tensor, warm_map: dict[int, list[int]]) -> None:
    prior_bias = -math.log((1.0 - 0.01) / 0.01)
    with torch.no_grad():
        nn.init.normal_(dst.weight, mean=0.0, std=0.01)
        nn.init.constant_(dst.bias, prior_bias)
        for tgt_cls, src_ids in warm_map.items():
            dst.weight[tgt_cls].copy_(src_w[src_ids].mean(dim=0))
            dst.bias[tgt_cls].copy_(src_b[src_ids].mean(dim=0))


def build_prml_rfdetr(
    weights_path: Path,
    shape: tuple[int, int] = (704, 1280),
    grad_ckpt: bool = False,
    load_pretrained: bool = True,
    warm_map: dict[int, list[int]] | None = COCO91_WARM_MAP,
    lr: float = 1e-4,
    lr_encoder: float = 1.5e-4,
    lr_vit_layer_decay: float = 0.8,
    lr_component_decay: float = 0.7,
    weight_decay: float = 1e-4,
    num_select: int = 300,
):
    _bootstrap_rfdetr()
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors, build_model

    rf_args = make_rfdetr_args(
        shape=shape,
        num_classes=len(CLASS_NAMES),
        grad_ckpt=grad_ckpt,
        lr=lr,
        lr_encoder=lr_encoder,
        lr_vit_layer_decay=lr_vit_layer_decay,
        lr_component_decay=lr_component_decay,
        weight_decay=weight_decay,
        num_select=num_select,
    )
    model = build_model(rf_args)
    criterion, postprocess = build_criterion_and_postprocessors(rf_args)

    if load_pretrained:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model_sd = model.state_dict()
        loadable = {}
        skipped = []
        for k, v in sd.items():
            if k in model_sd and model_sd[k].shape == v.shape:
                loadable[k] = v
            else:
                skipped.append(k)
        incomp = model.load_state_dict(loadable, strict=False)
        # Expect only the resized classification heads + unused _kp_active_mask.
        print(
            f"Loaded {len(loadable)}/{len(sd)} pretrained tensors | skipped={len(skipped)} ({skipped[:4]}) | "
            f"missing={len(incomp.missing_keys)}",
            flush=True,
        )
        if warm_map:
            if "class_embed.weight" in sd and "class_embed.bias" in sd:
                _warm_start_linear(model.class_embed, sd["class_embed.weight"], sd["class_embed.bias"], warm_map)
            if model.two_stage and model.transformer.enc_out_class_embed is not None:
                for i, head in enumerate(model.transformer.enc_out_class_embed):
                    wk = f"transformer.enc_out_class_embed.{i}.weight"
                    bk = f"transformer.enc_out_class_embed.{i}.bias"
                    if wk in sd and bk in sd:
                        _warm_start_linear(head, sd[wk], sd[bk], warm_map)
            print(f"Semantic COCO-91 warm-start applied to decoder + {len(model.transformer.enc_out_class_embed)} enc heads ({len(warm_map)}/12 classes).", flush=True)

    return model, criterion, postprocess, rf_args


def build_optimizer_param_groups(rf_args: SimpleNamespace, model: nn.Module) -> list[dict]:
    """Mirror RF-DETR's official DINOv2 layer-wise LR decay + component decay + bucket merging."""
    backbone = model.backbone[0]
    backbone_pairs = backbone.get_named_param_lr_pairs(rf_args, prefix="backbone.0")
    single_groups = []
    for _, pdict in backbone_pairs.items():
        if pdict["params"].requires_grad:
            single_groups.append(pdict)

    decoder_key = "transformer.decoder"
    for name, param in model.named_parameters():
        if not param.requires_grad or name in backbone_pairs:
            continue
        lr_val = rf_args.lr * rf_args.lr_component_decay if decoder_key in name else rf_args.lr
        wd_val = 0.0 if (param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()) else rf_args.weight_decay
        single_groups.append({"params": param, "lr": lr_val, "weight_decay": wd_val})

    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for g in single_groups:
        key = (round(float(g["lr"]), 10), round(float(g.get("weight_decay", rf_args.weight_decay)), 10))
        buckets.setdefault(key, []).append(g["params"])

    merged = [{"params": params, "lr": lr_val, "weight_decay": wd_val} for (lr_val, wd_val), params in buckets.items()]
    lrs = sorted({round(g["lr"], 8) for g in merged})
    print(f"Optimizer param groups: {len(merged)} merged buckets | LR range: [{lrs[0]:.2e} .. {lrs[-1]:.2e}]", flush=True)
    return merged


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


def random_crop_rgb(rgb: np.ndarray, cls: np.ndarray, xyxy: np.ndarray, min_scale: float = 0.60):
    h, w = rgb.shape[:2]
    if len(cls) == 0:
        return rgb, cls, xyxy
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
            return rgb[y0:y1, x0:x1], cls[keep], np.clip(out_xyxy, 0.0, 1.0)
    return rgb, cls, xyxy


def color_jitter_rgb(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-6.0, 6.0)) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.72, 1.28), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.75, 1.25), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def pack_rgb_tensor(rgb: np.ndarray, img_h: int, img_w: int) -> torch.Tensor:
    if rgb.shape[:2] != (img_h, img_w):
        interp = cv2.INTER_AREA if rgb.shape[0] > img_h else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (img_w, img_h), interpolation=interp)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class PRMLRGBDataset(Dataset):
    def __init__(self, image_paths: list[Path], img_h: int, img_w: int, train: bool = True):
        self.paths = list(image_paths)
        self.img_h = img_h
        self.img_w = img_w
        self.train = train
        self.min_crop_scale = 0.60
        self.p_crop = 0.70

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]
        cls, xyxy = load_yolo_labels(p)

        if self.train:
            if random.random() < self.p_crop:
                rgb, cls, xyxy = random_crop_rgb(rgb, cls, xyxy, min_scale=self.min_crop_scale)
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                if len(xyxy):
                    x1 = 1.0 - xyxy[:, 2]
                    x2 = 1.0 - xyxy[:, 0]
                    xyxy = np.stack([x1, xyxy[:, 1], x2, xyxy[:, 3]], axis=1)
            if random.random() < 0.5:
                rgb = color_jitter_rgb(rgb)

        if len(xyxy):
            cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
            cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
            bw = np.clip(xyxy[:, 2] - xyxy[:, 0], 1e-4, 1.0)
            bh = np.clip(xyxy[:, 3] - xyxy[:, 1], 1e-4, 1.0)
            boxes_cxcywh = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
        else:
            boxes_cxcywh = np.zeros((0, 4), dtype=np.float32)

        tensor = pack_rgb_tensor(rgb, self.img_h, self.img_w)
        target = {
            "labels": torch.from_numpy(cls.astype(np.int64)),
            "boxes": torch.from_numpy(boxes_cxcywh),
            "orig_size": (orig_h, orig_w),
            "path": str(p),
            "suffix": p.suffix.lower(),
            "gt_xyxy_px": xyxy * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32),
            "gt_cls": cls,
        }
        return tensor, target


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


class ModelEMA:
    """RF-DETR ramp-up EMA: effective decay = decay * (1 - exp(-step / tau))."""

    def __init__(self, model: nn.Module, decay: float = 0.993, tau: int = 100):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / float(max(1, self.tau))))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    avg = {}
    n = float(len(states))
    for k in states[0]:
        if states[0][k].dtype.is_floating_point:
            acc = states[0][k].float().clone()
            for s in states[1:]:
                acc.add_(s[k].float())
            avg[k] = (acc / n).to(states[0][k].dtype)
        else:
            avg[k] = states[-1][k].clone()
    return avg


def compute_metrics(records, tiny_px=32):
    stats = []
    tiny_total = 0
    tiny_matched = 0
    for rec in records:
        pred = torch.from_numpy(rec["pred"]) if len(rec["pred"]) else torch.zeros((0, 6), dtype=torch.float32)
        gt_b = torch.from_numpy(rec["gt_boxes"]) if len(rec["gt_boxes"]) else torch.zeros((0, 4), dtype=torch.float32)
        gt_c = torch.from_numpy(rec["gt_cls"]).long() if len(rec["gt_cls"]) else torch.zeros((0,), dtype=torch.long)

        if len(pred) == 0:
            if len(gt_c):
                stats.append((torch.zeros((0, 10), dtype=torch.bool), torch.zeros((0,)), torch.zeros((0,)), gt_c))
        elif len(gt_c) == 0:
            stats.append((torch.zeros((len(pred), 10), dtype=torch.bool), pred[:, 4], pred[:, 5], gt_c))
        else:
            iou = box_iou(gt_b, pred[:, :4])
            correct = BaseValidator.match_predictions(VALIDATOR_STUB, pred[:, 5], gt_c, iou)
            stats.append((correct, pred[:, 4], pred[:, 5], gt_c))

        if len(gt_c):
            wh = gt_b[:, 2:4] - gt_b[:, :2]
            tiny_mask = (wh[:, 0] < tiny_px) | (wh[:, 1] < tiny_px)
            tiny_total += int(tiny_mask.sum())
            if tiny_mask.any() and len(pred):
                p25 = pred[pred[:, 4] >= 0.25]
                if len(p25):
                    iou_t = box_iou(gt_b[tiny_mask], p25[:, :4])
                    same = gt_c[tiny_mask, None] == p25[None, :, 5].long()
                    tiny_matched += int(((iou_t >= 0.5) & same).any(dim=1).sum())

    if not stats:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "recall@0.25": 0.0, "tiny_matched": "0/0", "per_class": {}}

    tp = torch.cat([s[0] for s in stats], 0).numpy()
    conf = torch.cat([s[1] for s in stats], 0).numpy()
    pcls = torch.cat([s[2] for s in stats], 0).numpy()
    tcls = torch.cat([s[3] for s in stats], 0).numpy()
    res = ap_per_class(tp, conf, pcls, tcls, plot=False, names=dict(enumerate(CLASS_NAMES)))
    ap, unique_cls = res[5], res[6].astype(int)

    per_class = {}
    for idx, c in enumerate(unique_cls):
        per_class[CLASS_NAMES[int(c)]] = {
            "instances": int((tcls == c).sum()),
            "mAP50": round(float(ap[idx, 0]), 5),
            "mAP75": round(float(ap[idx, 5]), 5),
            "mAP50-95": round(float(ap[idx].mean()), 5),
        }

    gt_count = max(1, len(tcls))
    r25 = float(tp[conf >= 0.25, 0].sum() / gt_count) if len(conf) else 0.0
    return {
        "mAP50-95": round(float(ap.mean()), 5),
        "mAP50": round(float(ap[:, 0].mean()), 5),
        "mAP75": round(float(ap[:, 5].mean()), 5),
        "recall@0.25": round(r25, 5),
        "tiny_matched": f"{tiny_matched}/{tiny_total}",
        "per_class": per_class,
    }


@torch.no_grad()
def predict_batch(model, postprocess, tensors, orig_shapes, max_det=100, conf_thr=0.001):
    _bootstrap_rfdetr()
    from rfdetr.utilities.tensors import NestedTensor

    x = torch.stack(tensors, dim=0).cuda(non_blocking=True)
    bsz, _, h_in, w_in = x.shape
    mask = torch.zeros((bsz, h_in, w_in), dtype=torch.bool, device=x.device)
    target_sizes = torch.tensor(orig_shapes, dtype=torch.long, device=x.device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(NestedTensor(x, mask))
    # PostProcess in float32 for accurate topk & box scaling
    out_f32 = {
        "pred_logits": out["pred_logits"].float(),
        "pred_boxes": out["pred_boxes"].float(),
    }
    results = postprocess(out_f32, target_sizes)

    preds = []
    for res, (h, w) in zip(results, orig_shapes):
        scores = res["scores"].cpu().numpy()
        labels = res["labels"].cpu().numpy()
        boxes = res["boxes"].cpu().numpy()
        keep = (scores >= conf_thr) & (labels >= 0) & (labels < len(CLASS_NAMES))
        scores, labels, boxes = scores[keep], labels[keep], boxes[keep]
        if len(scores) == 0:
            preds.append(np.zeros((0, 6), dtype=np.float32))
            continue
        order = np.argsort(-scores, kind="stable")[:max_det]
        scores, labels, boxes = scores[order], labels[order], boxes[order]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h))
        valid = (boxes[:, 2] - boxes[:, 0] > 0.5) & (boxes[:, 3] - boxes[:, 1] > 0.5)
        arr = np.column_stack([boxes[valid], scores[valid], labels[valid]]).astype(np.float32)
        preds.append(arr)
    return preds


@torch.no_grad()
def evaluate(model, postprocess, loader, max_det=100, conf_thr=0.001):
    model.eval()
    records = []
    for imgs, targets in loader:
        shapes = [t["orig_size"] for t in targets]
        preds = predict_batch(model, postprocess, list(imgs), shapes, max_det=max_det, conf_thr=conf_thr)
        for pred, t in zip(preds, targets):
            records.append(
                {
                    "pred": pred,
                    "gt_boxes": t["gt_xyxy_px"],
                    "gt_cls": t["gt_cls"],
                    "suffix": t["suffix"],
                }
            )
    return {
        "all": compute_metrics(records),
        "png_1080p": compute_metrics([r for r in records if r["suffix"] == ".png"]),
        "jpg_360p": compute_metrics([r for r in records if r["suffix"] == ".jpg"]),
    }


def load_image_list(path: Path) -> list[Path]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [Path(ln) if Path(ln).is_absolute() else (ROOT / ln).resolve() for ln in lines]


def build_weighted_train_list(paths: list[Path], jpg_weight: float) -> list[Path]:
    out = []
    extra = int(round(jpg_weight)) - 1
    for p in paths:
        out.append(p)
        if p.suffix.lower() == ".jpg" and extra > 0:
            out.extend([p] * extra)
    return out


def train(args) -> None:
    _bootstrap_rfdetr()
    from rfdetr.utilities.tensors import NestedTensor

    seed_everything(args.seed)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = ROOT / "runs" / args.name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    if args.full_data:
        vis_dir = ROOT / "data/Train2000/visible"
        base_train = sorted(p for p in vis_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        val_items = []
        assert len(base_train) == 2000, f"Expected 2000 Train2000 images, got {len(base_train)}"
    else:
        if not args.train_list.exists() or not args.val_list.exists():
            prepare_split()
        base_train = load_image_list(args.train_list)
        val_items = load_image_list(args.val_list)

    train_items = build_weighted_train_list(base_train, args.jpg_weight)
    n_png = sum(1 for p in train_items if p.suffix.lower() == ".png")
    n_jpg = sum(1 for p in train_items if p.suffix.lower() == ".jpg")
    print(f"Dataset: train={len(train_items)} (png={n_png}, jpg={n_jpg}, jpg_weight={args.jpg_weight}) | val={len(val_items)}", flush=True)

    model, criterion, postprocess, rf_args = build_prml_rfdetr(
        weights_path=args.weights,
        shape=(args.img_h, args.img_w),
        grad_ckpt=args.grad_ckpt,
        load_pretrained=True,
        warm_map=COCO91_WARM_MAP,
        lr=args.lr,
        lr_encoder=args.lr_encoder,
        lr_vit_layer_decay=args.lr_vit_layer_decay,
        lr_component_decay=args.lr_component_decay,
        weight_decay=args.weight_decay,
        num_select=300,
    )
    model.cuda()
    criterion.cuda()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    resolved = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_samples": len(train_items),
        "val_samples": len(val_items),
        "total_params_m": round(n_params, 2),
        "multi_scale_hw": MULTI_SCALE_HW if args.multi_scale else [[args.img_h, args.img_w]],
    }
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    load_h = max(args.img_h, max(hw[0] for hw in MULTI_SCALE_HW)) if args.multi_scale else args.img_h
    load_w = max(args.img_w, max(hw[1] for hw in MULTI_SCALE_HW)) if args.multi_scale else args.img_w

    train_ds = PRMLRGBDataset(train_items, load_h, load_w, train=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = None
    if val_items:
        val_ds = PRMLRGBDataset(val_items, args.img_h, args.img_w, train=False)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )

    param_groups = build_optimizer_param_groups(rf_args, model)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / float(args.grad_accum))
    total_opt_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(round(args.warmup_epochs * steps_per_epoch)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay, tau=args.ema_tau)

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "loss_ce", "loss_bbox", "loss_giou", "grad_norm", "mAP50-95", "mAP50", "mAP75", "png_mAP50-95", "jpg_mAP50-95", "epoch_sec"]
        )

    best_map = -1.0
    swa_states: list[dict[str, torch.Tensor]] = []
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        if epoch > args.epochs - args.close_mosaic_epochs:
            train_ds.min_crop_scale = 0.78
            train_ds.p_crop = 0.40
        else:
            train_ds.min_crop_scale = 0.60
            train_ds.p_crop = 0.70

        model.train()
        criterion.train()
        loss_sum = ce_sum = bbox_sum = giou_sum = gnorm_sum = 0.0
        n_batches = 0
        n_opt_epoch = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.cuda(non_blocking=True)
            if args.multi_scale:
                target_hw = (args.img_h, args.img_w) if epoch > args.epochs - args.close_mosaic_epochs else random.choice(MULTI_SCALE_HW)
                if imgs.shape[-2:] != target_hw:
                    imgs = F.interpolate(imgs, size=target_hw, mode="bilinear", align_corners=False)

            bsz, _, h_in, w_in = imgs.shape
            mask = torch.zeros((bsz, h_in, w_in), dtype=torch.bool, device=imgs.device)
            samples = NestedTensor(imgs, mask)
            rf_targets = [
                {
                    "labels": t["labels"].cuda(non_blocking=True),
                    "boxes": t["boxes"].cuda(non_blocking=True),
                }
                for t in targets
            ]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(samples, rf_targets)
                loss_dict = criterion(outputs, rf_targets)
                loss = sum(loss_dict[k] * criterion.weight_dict[k] for k in loss_dict if k in criterion.weight_dict)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {b_idx}: {loss.item()}")

            (loss / float(args.grad_accum)).backward()
            loss_sum += float(loss.detach())
            ce_sum += float(loss_dict.get("loss_ce", 0.0).detach())
            bbox_sum += float(loss_dict.get("loss_bbox", 0.0).detach())
            giou_sum += float(loss_dict.get("loss_giou", 0.0).detach())
            n_batches += 1

            is_step = (b_idx % args.grad_accum == 0) or (b_idx == len(train_loader))
            if is_step:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                gnorm_sum += gnorm
                n_opt_epoch += 1
                opt_step += 1

            if args.max_steps and opt_step >= args.max_steps:
                break

        avg_loss = loss_sum / max(1, n_batches)
        avg_ce = ce_sum / max(1, n_batches)
        avg_bbox = bbox_sum / max(1, n_batches)
        avg_giou = giou_sum / max(1, n_batches)
        avg_gnorm = gnorm_sum / max(1, n_opt_epoch)
        dt = monotonic() - t0

        if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
            swa_states.append({k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()})

        if val_loader is None:
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, round(avg_loss, 4), round(avg_ce, 4), round(avg_bbox, 4), round(avg_giou, 4), round(avg_gnorm, 2), "", "", "", "", "", round(dt, 1)])
            print(
                f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} (ce={avg_ce:.3f}, l1={avg_bbox:.3f}, giou={avg_giou:.3f}) | "
                f"gn={avg_gnorm:.2f} | lr={optimizer.param_groups[-1]['lr']:.2e} | {dt:.1f}s",
                flush=True,
            )
            if epoch == args.epochs or (args.save_every and epoch % args.save_every == 0):
                torch.save({"epoch": epoch, "model_state_dict": ema.ema.state_dict()}, run_dir / "weights/last.pt")
        else:
            ev = evaluate(ema.ema, postprocess, val_loader, max_det=args.max_det)
            a, p, j = ev["all"], ev["png_1080p"], ev["jpg_360p"]
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [epoch, round(avg_loss, 4), round(avg_ce, 4), round(avg_bbox, 4), round(avg_giou, 4), round(avg_gnorm, 2), a["mAP50-95"], a["mAP50"], a["mAP75"], p["mAP50-95"], j["mAP50-95"], round(dt, 1)]
                )
            marker = ""
            if a["mAP50-95"] > best_map:
                best_map = a["mAP50-95"]
                torch.save({"epoch": epoch, "mAP50-95": best_map, "model_state_dict": ema.ema.state_dict()}, run_dir / "weights/best.pt")
                (run_dir / "best_eval.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
                marker = " *BEST*"
            print(
                f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} (ce={avg_ce:.3f}, l1={avg_bbox:.3f}, giou={avg_giou:.3f}) | "
                f"gn={avg_gnorm:.2f} | mAP50-95={a['mAP50-95']:.5f} (50={a['mAP50']:.4f}, 75={a['mAP75']:.4f}) | "
                f"PNG={p['mAP50-95']:.5f} JPG={j['mAP50-95']:.5f} | {dt:.1f}s{marker}",
                flush=True,
            )

        if args.max_steps and opt_step >= args.max_steps:
            break

    if swa_states:
        swa_sd = average_state_dicts(swa_states)
        swa_path = run_dir / "weights/swa.pt"
        if val_loader is None:
            torch.save({"epoch": args.epochs, "swa_count": len(swa_states), "model_state_dict": swa_sd}, swa_path)
            print(f"Saved SWA checkpoint ({len(swa_states)} epochs averaged) -> {swa_path}", flush=True)
        else:
            ema.ema.load_state_dict(swa_sd, strict=True)
            ev_swa = evaluate(ema.ema, postprocess, val_loader, max_det=args.max_det)
            sa = ev_swa["all"]
            torch.save({"epoch": args.epochs, "swa_count": len(swa_states), "mAP50-95": sa["mAP50-95"], "model_state_dict": swa_sd}, swa_path)
            (run_dir / "swa_eval.json").write_text(json.dumps(ev_swa, indent=2) + "\n", encoding="utf-8")
            print(f"SWA ({len(swa_states)} eps) | mAP50-95={sa['mAP50-95']:.5f} (50={sa['mAP50']:.4f}, 75={sa['mAP75']:.4f})", flush=True)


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
    model, _, postprocess, _ = build_prml_rfdetr(
        weights_path=args.weights,
        shape=(args.img_h, args.img_w),
        grad_ckpt=False,
        load_pretrained=False,
        warm_map=None,
        num_select=300,
    )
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
            rgbs = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in chunk]
            shapes = [im.shape[:2] for im in rgbs]
            base_preds = predict_batch(
                model,
                postprocess,
                [pack_rgb_tensor(im, args.img_h, args.img_w) for im in rgbs],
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
                        crops_t.append(pack_rgb_tensor(rgbs[bi][y0:y1, x0:x1], args.img_h, args.img_w))
                        crops_sh.append((y1 - y0, x1 - x0))
                    tpreds = predict_batch(model, postprocess, crops_t, crops_sh, max_det=args.max_det, conf_thr=args.conf)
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
        "candidate": args.mode_name or (f"rfdetr_large_local_{args.img_h}x{args.img_w}" if local_cfg else f"rfdetr_large_{args.img_h}x{args.img_w}"),
        "arch": "rfdetr_large_2026_rgb",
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

    p_train = sub.add_parser("train", help="Train RGB RF-DETR-Large (2026).")
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p_train.add_argument("--train-list", type=Path, default=DEFAULT_TRAIN_LIST)
    p_train.add_argument("--val-list", type=Path, default=DEFAULT_VAL_LIST)
    p_train.add_argument("--full-data", action="store_true")
    p_train.add_argument("--jpg-weight", type=float, default=2.0)
    p_train.add_argument("--multi-scale", action="store_true")
    p_train.add_argument("--close-mosaic-epochs", type=int, default=4)
    p_train.add_argument("--swa-epochs", type=int, default=4)
    p_train.add_argument("--img-h", type=int, default=704)
    p_train.add_argument("--img-w", type=int, default=1280)
    p_train.add_argument("--epochs", type=int, default=18)
    p_train.add_argument("--batch", type=int, default=4)
    p_train.add_argument("--grad-accum", type=int, default=2)
    p_train.add_argument("--grad-ckpt", action="store_true")
    p_train.add_argument("--workers", type=int, default=6)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--lr-encoder", type=float, default=1.5e-4)
    p_train.add_argument("--lr-vit-layer-decay", type=float, default=0.8)
    p_train.add_argument("--lr-component-decay", type=float, default=0.7)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--warmup-epochs", type=float, default=1.0)
    p_train.add_argument("--grad-clip-norm", type=float, default=1.0)
    p_train.add_argument("--ema-decay", type=float, default=0.993)
    p_train.add_argument("--ema-tau", type=int, default=100)
    p_train.add_argument("--max-det", type=int, default=100)
    p_train.add_argument("--save-every", type=int, default=0)
    p_train.add_argument("--max-steps", type=int, default=0)
    p_train.add_argument("--seed", type=int, default=SEED)

    p_exp = sub.add_parser("export", help="Export verified Test1000 results.zip.")
    p_exp.add_argument("--checkpoint", type=Path, required=True)
    p_exp.add_argument("--output-dir", type=Path, required=True)
    p_exp.add_argument("--local-config", type=Path)
    p_exp.add_argument("--mode-name")
    p_exp.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p_exp.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    p_exp.add_argument("--img-h", type=int, default=704)
    p_exp.add_argument("--img-w", type=int, default=1280)
    p_exp.add_argument("--batch", type=int, default=8)
    p_exp.add_argument("--conf", type=float, default=0.001)
    p_exp.add_argument("--max-det", type=int, default=100)

    args = parser.parse_args()
    if args.stage == "train":
        train(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
