#!/usr/bin/env python3
"""PRML Multimodal Detection - Decoupled Anisotropic Pure Box Refiner (PureBoxRefiner).

Addresses the three localization bottlenecks of the coupled v1 ROI refiner:
  1. Task conflict: Removes all scoring/classification heads and all 88% background FPs.
     Trains strictly on positive boxes (real OOF proposals with same-class IoU >= 0.45
     + moderate jittered GTs), cutting crops/img by ~65% (~20 min/fold).
  2. Aspect-ratio crushing on elongated objects: Replaces square 1.8*max(w,h) crops with
     anisotropic box-aligned crops (independently expanding width by 1.6*bw and height by
     1.6*bh, clamped at min 32px), giving ~3x wider horizontal resolution on person/car/boat.
  3. Coarse 7x7 spatial bottleneck without overfitting: Uses Stride-16 (14x14) + Stride-32
     (7x7->14x14) fused features with orthogonal 1D Edge-Strip Directional Pooling
     (mask-weighted x-strip of length 14 for left/right edges + y-strip of length 14 for
     top/bottom edges + compact 4x4 layout), keeping head dim < v1 (1444-d vs 1572-d).
  4. Scale-free monitoring: Tracks parameter-free TP IoU shift (loose [0.50,0.75) vs
     tight >=0.80) and multi-beta box-only mAP every epoch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_prml_roi_refiner import (  # noqa: E402
    BOX_DELTA_CLAMP,
    CLASS_NAMES,
    CROP_SIZE,
    GEOM_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DualRGBIRMaskStem,
    _load_ckpt_weights_fp32,
    _overlap,
    _worker_init_fn,
    apply_box_delta_np,
    apply_export_postproc,
    compute_box_delta,
    compute_metrics,
    flip_delta_x,
    jitter_gt_box,
    mirror_box_x,
    pairwise_giou_loss,
    read_rgb_ir_arrays,
    resolve_vis_path,
    seed_everything,
    summarize,
    write_submission_zip,
)

NUM_CLASSES = len(CLASS_NAMES)
ANISO_EXPAND = 1.6
ANISO_MIN_SIDE = 32.0


def crop_aniso_bounds(
    box_xyxy: np.ndarray,
    hw: tuple[int, int],
    expand: float = ANISO_EXPAND,
    min_side: float = ANISO_MIN_SIDE,
) -> tuple[float, float, float, float, int, int, int, int]:
    """Exact anisotropic integer crop window (ix0, iy0, cw_int, ch_int) centered on proposal box."""
    h, w = hw
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    x1 = max(0.0, min(x1, float(w - 1)))
    y1 = max(0.0, min(y1, float(h - 1)))
    x2 = max(x1 + 1.0, min(x2, float(w)))
    y2 = max(y1 + 1.0, min(y2, float(h)))

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    cw_int = max(1, int(math.ceil(max(expand * bw, min_side))))
    ch_int = max(1, int(math.ceil(max(expand * bh, min_side))))
    ix0 = int(math.floor(cx - 0.5 * cw_int))
    iy0 = int(math.floor(cy - 0.5 * ch_int))
    return x1, y1, x2, y2, ix0, iy0, cw_int, ch_int


def extract_7ch_aniso_crop(
    rgb: np.ndarray,
    ir: np.ndarray,
    box_xyxy: np.ndarray,
    crop_size: int = CROP_SIZE,
    expand: float = ANISO_EXPAND,
    min_side: float = ANISO_MIN_SIDE,
    zero_ir: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Extract anisotropic native-resolution RGB+IR crop + exact 7th-channel proposal mask.

    Returns:
      - crop: float32 (7, crop_size, crop_size)
      - geom: float32 (4,): [bw/cw_int, bh/ch_int, log(bw/bh), log(max(bw,bh)/crop_size)]
      - mirror_axis_x: exact physical horizontal-flip axis (ix0 + 0.5 * cw_int)
      - box_clamped: float32 (4,) clamped [x1, y1, x2, y2]
    """
    h, w = rgb.shape[:2]
    x1, y1, x2, y2, ix0, iy0, cw_int, ch_int = crop_aniso_bounds(box_xyxy, (h, w), expand=expand, min_side=min_side)
    ix1 = ix0 + cw_int
    iy1 = iy0 + ch_int

    sx0, sy0 = max(0, ix0), max(0, iy0)
    sx1, sy1 = min(w, ix1), min(h, iy1)
    dx0, dy0 = sx0 - ix0, sy0 - iy0
    dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)

    patch_rgb = np.full((ch_int, cw_int, 3), 128, dtype=np.uint8)
    patch_ir = np.zeros((ch_int, cw_int, 3), dtype=np.uint8)
    if sx1 > sx0 and sy1 > sy0:
        patch_rgb[dy0:dy1, dx0:dx1] = rgb[sy0:sy1, sx0:sx1]
        if not zero_ir:
            patch_ir[dy0:dy1, dx0:dx1] = ir[sy0:sy1, sx0:sx1]

    rgb_r = cv2.resize(patch_rgb, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    ir_r = cv2.resize(patch_ir, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)

    rgb_f = (rgb_r.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    if zero_ir or (int(patch_ir.max()) == 0):
        ir_f = np.zeros((3, crop_size, crop_size), dtype=np.float32)
    else:
        ir_f = (ir_r.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

    sx = float(crop_size) / float(cw_int)
    sy = float(crop_size) / float(ch_int)
    mx1 = int(np.clip(round((x1 - ix0) * sx), 0, crop_size - 1))
    my1 = int(np.clip(round((y1 - iy0) * sy), 0, crop_size - 1))
    mx2 = int(np.clip(round((x2 - ix0) * sx), mx1 + 1, crop_size))
    my2 = int(np.clip(round((y2 - iy0) * sy), my1 + 1, crop_size))

    mask = np.zeros((1, crop_size, crop_size), dtype=np.float32)
    mask[0, my1:my2, mx1:mx2] = 1.0

    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    geom = np.array(
        [
            bw / float(cw_int),
            bh / float(ch_int),
            math.log(bw / bh),
            math.log(max(bw, bh) / float(crop_size)),
        ],
        dtype=np.float32,
    )
    mirror_axis_x = float(ix0) + 0.5 * float(cw_int)
    box_clamped = np.array([x1, y1, x2, y2], dtype=np.float32)
    return np.concatenate([rgb_f, ir_f, mask], axis=0), geom, mirror_axis_x, box_clamped


class PositiveBoxDataset(Dataset):
    """Image-grouped dataset yielding ONLY positive boxes during training, or top_k proposals during inference."""

    def __init__(
        self,
        records: list[dict],
        top_k: int = 60,
        expand: float = ANISO_EXPAND,
        pos_iou_thr: float = 0.45,
        max_real_pos_per_img: int = 30,
        jitter_per_gt: int = 2,
        max_jitter_per_img: int = 16,
        tight_gt_prob: float = 0.15,
        train: bool = True,
        ir_drop_p: float = 0.15,
        zero_ir: bool = False,
        seed: int = 20261217,
    ):
        self.records = records
        self.top_k = int(top_k)
        self.expand = float(expand)
        self.pos_iou_thr = float(pos_iou_thr)
        self.max_real_pos_per_img = int(max_real_pos_per_img)
        self.jitter_per_gt = int(jitter_per_gt) if train else 0
        self.max_jitter_per_img = int(max_jitter_per_img) if train else 0
        self.tight_gt_prob = float(tight_gt_prob) if train else 0.0
        self.train = bool(train)
        self.ir_drop_p = float(ir_drop_p) if train else 0.0
        self.zero_ir = bool(zero_ir)
        self.seed = int(seed)
        self.epoch = 0

        # Precompute positive proposal indices for training records
        self.pos_indices: list[np.ndarray | None] = []
        if self.train:
            for rec in records:
                mi = rec["max_iou"][: self.top_k]
                self.pos_indices.append(np.where(mi >= self.pos_iou_thr)[0])
        else:
            self.pos_indices = [None] * len(records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        rgb, ir = read_rgb_ir_arrays(resolve_vis_path(rec))
        h, w = rgb.shape[:2]
        rng = random.Random(self.seed + self.epoch * 100003 + idx * 97)
        drop_ir = self.zero_ir or (self.train and rng.random() < self.ir_drop_p)

        crops, geoms, cls_ids = [], [], []
        prop_boxes, gt_boxes, delta_tgts = [], [], []

        if self.train:
            preds = rec["preds"][: self.top_k]
            best_gt = rec["best_gt"][: self.top_k]
            # 1. Real positive OOF proposals (bounded per image to guarantee zero OOM on crowded scenes)
            pos_idxs = list(self.pos_indices[idx])
            if len(pos_idxs) > self.max_real_pos_per_img:
                rng.shuffle(pos_idxs)
                pos_idxs = pos_idxs[: self.max_real_pos_per_img]
            for j in pos_idxs:
                pb = preds[j, :4].astype(np.float32)
                gb = best_gt[j].astype(np.float32)
                ci = int(preds[j, 5])
                crop, geom, axis_x, pb_c = extract_7ch_aniso_crop(rgb, ir, pb, expand=self.expand, zero_ir=drop_ir)
                dt = compute_box_delta(pb_c, gb)
                p_out, g_out = pb_c, gb
                if rng.random() < 0.5:
                    crop = crop[:, :, ::-1].copy()
                    dt = flip_delta_x(dt)
                    p_out = mirror_box_x(pb_c, axis_x)
                    g_out = mirror_box_x(gb, axis_x)
                crops.append(crop)
                geoms.append(geom)
                cls_ids.append(ci)
                prop_boxes.append(p_out)
                gt_boxes.append(g_out)
                delta_tgts.append(dt)

            # 2. Moderate jittered GTs (prioritizing rare/weak classes for balanced localization)
            gt_arr = rec["gt"]
            gt_cls = rec["gt_cls"]
            if len(gt_arr) > 0 and self.jitter_per_gt > 0:
                order = list(range(len(gt_arr)))
                order.sort(key=lambda j: (0 if int(gt_cls[j]) in (1, 4, 5, 7, 9, 10, 11) else 1, rng.random()))
                added = 0
                for gi in order:
                    if added >= self.max_jitter_per_img:
                        break
                    for _ in range(self.jitter_per_gt):
                        if added >= self.max_jitter_per_img:
                            break
                        jb = jitter_gt_box(gt_arr[gi], (h, w), rng, tight=(rng.random() < self.tight_gt_prob))
                        if jb is None:
                            continue
                        gb = gt_arr[gi].astype(np.float32)
                        ci = int(gt_cls[gi])
                        crop, geom, axis_x, jb_c = extract_7ch_aniso_crop(rgb, ir, jb, expand=self.expand, zero_ir=drop_ir)
                        dt = compute_box_delta(jb_c, gb)
                        p_out, g_out = jb_c, gb
                        if rng.random() < 0.5:
                            crop = crop[:, :, ::-1].copy()
                            dt = flip_delta_x(dt)
                            p_out = mirror_box_x(jb_c, axis_x)
                            g_out = mirror_box_x(gb, axis_x)
                        crops.append(crop)
                        geoms.append(geom)
                        cls_ids.append(ci)
                        prop_boxes.append(p_out)
                        gt_boxes.append(g_out)
                        delta_tgts.append(dt)
                        added += 1
        else:
            preds = rec["preds"][: self.top_k]
            for j in range(len(preds)):
                pb = preds[j, :4].astype(np.float32)
                ci = int(preds[j, 5])
                crop, geom, _, pb_c = extract_7ch_aniso_crop(rgb, ir, pb, expand=self.expand, zero_ir=drop_ir)
                crops.append(crop)
                geoms.append(geom)
                cls_ids.append(ci)
                prop_boxes.append(pb_c)
                gt_boxes.append(np.zeros(4, dtype=np.float32))
                delta_tgts.append(np.zeros(4, dtype=np.float32))

        if not crops:
            return {
                "img_idx": idx,
                "crops": torch.zeros((0, 7, CROP_SIZE, CROP_SIZE), dtype=torch.float32),
                "geoms": torch.zeros((0, GEOM_DIM), dtype=torch.float32),
                "cls_ids": torch.zeros((0,), dtype=torch.long),
                "prop_boxes": torch.zeros((0, 4), dtype=torch.float32),
                "gt_boxes": torch.zeros((0, 4), dtype=torch.float32),
                "delta_tgt": torch.zeros((0, 4), dtype=torch.float32),
            }

        return {
            "img_idx": idx,
            "crops": torch.from_numpy(np.stack(crops, axis=0)),
            "geoms": torch.from_numpy(np.stack(geoms, axis=0)),
            "cls_ids": torch.tensor(cls_ids, dtype=torch.long),
            "prop_boxes": torch.from_numpy(np.stack(prop_boxes, axis=0)),
            "gt_boxes": torch.from_numpy(np.stack(gt_boxes, axis=0)),
            "delta_tgt": torch.from_numpy(np.stack(delta_tgts, axis=0)),
        }


def collate_box_images(batch: list[dict]) -> dict:
    keys = ("crops", "geoms", "cls_ids", "prop_boxes", "gt_boxes", "delta_tgt")
    out = {k: torch.cat([b[k] for b in batch], dim=0) for k in keys}
    out["img_indices"] = [b["img_idx"] for b in batch]
    out["counts"] = [int(b["crops"].shape[0]) for b in batch]
    return out


class PureBoxRefiner(nn.Module):
    """Anisotropic 7-channel pure box offset regressor with orthogonal 1D Edge-Strip Directional Pooling."""

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        stochastic_depth_prob: float = 0.15,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        if backbone_name == "convnext_small":
            weights = tv_models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            net = tv_models.convnext_small(weights=weights, stochastic_depth_prob=stochastic_depth_prob)
            feat_dim = 768
        elif backbone_name == "convnext_base":
            weights = tv_models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
            net = tv_models.convnext_base(weights=weights, stochastic_depth_prob=stochastic_depth_prob)
            feat_dim = 1024
        else:
            raise ValueError(f"Unsupported backbone_name={backbone_name!r}")

        net.features[0][0] = DualRGBIRMaskStem(net.features[0][0])
        self.features = net.features

        # Fuse Stage-3 (14x14, Stride-16) and Stage-4 (7x7 -> 14x14, Stride-32)
        s3_dim = feat_dim // 2
        fpn_dim = 128
        self.lat_s3 = nn.Sequential(
            nn.Conv2d(s3_dim, fpn_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, fpn_dim),
            nn.GELU(),
        )
        self.lat_s4 = nn.Sequential(
            nn.Conv2d(feat_dim, fpn_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, fpn_dim),
            nn.GELU(),
        )
        self.fuse_14 = nn.Sequential(
            nn.Conv2d(fpn_dim * 2, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, fpn_dim),
            nn.GELU(),
        )

        # Orthogonal 1D Edge-Strip encoders: exact 14-bin x-profile (left/right) and 14-bin y-profile (top/bottom)
        self.x_strip_conv = nn.Sequential(
            nn.Conv1d(fpn_dim, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.y_strip_conv = nn.Sequential(
            nn.Conv1d(fpn_dim, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        # Compact 4x4 2D layout anchor (32 * 16 = 512)
        self.grid4_proj = nn.Sequential(
            nn.Conv2d(fpn_dim, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.cls_emb = nn.Embedding(num_classes, 32)
        in_dim = 32 * 14 + 32 * 14 + 32 * 16 + GEOM_DIM + 32  # 448 + 448 + 512 + 4 + 32 = 1444
        self.box_head = nn.Sequential(
            nn.Linear(in_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        # Near-zero init -> Epoch 0 starts at delta ~ 0 while keeping upstream backbone gradients live from step 0
        nn.init.normal_(self.box_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.box_head[-1].bias)

    def forward(self, crops: torch.Tensor, geoms: torch.Tensor, cls_ids: torch.Tensor) -> torch.Tensor:
        x = self.features[0](crops)
        x = self.features[1](x)
        x = self.features[2](x)
        x = self.features[3](x)
        x = self.features[4](x)
        f_s3 = self.features[5](x)  # (N, C/2, 14, 14)
        x = self.features[6](f_s3)
        f_s4 = self.features[7](x)  # (N, C, 7, 7)

        p3 = self.lat_s3(f_s3)
        p4 = F.interpolate(self.lat_s4(f_s4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
        f14 = self.fuse_14(torch.cat([p3, p4], dim=1))  # (N, 128, 14, 14)

        # Mask-guided orthogonal 1D pooling in fp32 for exact bf16 stability
        mask_14 = F.adaptive_avg_pool2d(crops[:, 6:7].float(), output_size=f14.shape[-2:]).clamp(0.0, 1.0)
        wy = mask_14.max(dim=3, keepdim=True).values  # (N, 1, 14, 1) vertical support of box
        wx = mask_14.max(dim=2, keepdim=True).values  # (N, 1, 1, 14) horizontal support of box
        f14_f = f14.float()

        # Pool over y-support to get clean 1D horizontal profile (N, 128, 14) for dx1, dx2
        x_prof = ((f14_f * wy).sum(dim=2) / wy.sum(dim=2).clamp(min=1e-4)).to(f14.dtype)
        # Pool over x-support to get clean 1D vertical profile (N, 128, 14) for dy1, dy2
        y_prof = ((f14_f * wx).sum(dim=3) / wx.sum(dim=3).clamp(min=1e-4)).to(f14.dtype)

        fx = self.x_strip_conv(x_prof).flatten(1)  # (N, 448)
        fy = self.y_strip_conv(y_prof).flatten(1)  # (N, 448)
        fg = self.grid4_proj(f14).flatten(1)       # (N, 512)
        ce = self.cls_emb(cls_ids)

        feat = torch.cat([fx, fy, fg, geoms.to(f14.dtype), ce.to(f14.dtype)], dim=-1)
        return BOX_DELTA_CLAMP * torch.tanh(self.box_head(feat))


def forward_bucketed(
    model: nn.Module,
    crops: torch.Tensor,
    geoms: torch.Tensor,
    cls_ids: torch.Tensor,
    buckets: tuple[int, ...] = (64, 128, 192),
) -> torch.Tensor:
    """Pad batch to fixed bucket size to avoid PyTorch 2.8/cuDNN 9 per-shape 12s recompilation.

    Because PureBoxRefiner uses exclusively LayerNorm/GroupNorm (zero BatchNorm), padding
    extra rows and slicing out[:n] is mathematically exact in both forward and backward.
    """
    n = int(crops.shape[0])
    if n == 0:
        return crops.new_zeros((0, 4))
    target = next((b for b in buckets if b >= n), n)
    if target == n:
        return model(crops, geoms, cls_ids)
    pad = target - n
    c_pad = crops.new_zeros((pad,) + tuple(crops.shape[1:]))
    c_pad[:, 6, 42:182, 42:182] = 1.0  # valid non-empty mask on dummy rows
    g_pad = geoms.new_zeros((pad,) + tuple(geoms.shape[1:]))
    cl_pad = cls_ids.new_zeros((pad,))
    out = model(
        torch.cat([crops, c_pad], dim=0),
        torch.cat([geoms, g_pad], dim=0),
        torch.cat([cls_ids, cl_pad], dim=0),
    )
    return out[:n]


def compute_pure_box_loss(delta: torch.Tensor, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    prop_b = batch["prop_boxes"].float()
    gt_b = batch["gt_boxes"].float()
    delta_t = batch["delta_tgt"].float().clamp(-BOX_DELTA_CLAMP, BOX_DELTA_CLAMP)
    d = delta.float()

    bw = (prop_b[:, 2] - prop_b[:, 0]).clamp(min=1.0)
    bh = (prop_b[:, 3] - prop_b[:, 1]).clamp(min=1.0)
    pred_b = torch.stack(
        [
            prop_b[:, 0] + d[:, 0] * bw,
            prop_b[:, 1] + d[:, 1] * bh,
            prop_b[:, 2] + d[:, 2] * bw,
            prop_b[:, 3] + d[:, 3] * bh,
        ],
        dim=-1,
    )
    l_giou = pairwise_giou_loss(pred_b, gt_b).mean()
    l_sl1 = F.smooth_l1_loss(d, delta_t, beta=0.03)
    total = l_giou + 2.5 * l_sl1
    return total, {"tot": float(total.detach()), "giou": float(l_giou.detach()), "sl1": float(l_sl1.detach())}


@torch.no_grad()
def predict_box_records(
    model: nn.Module,
    records: list[dict],
    top_k: int = 60,
    expand: float = ANISO_EXPAND,
    img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
    use_hflip_tta: bool = True,
    zero_ir: bool = False,
) -> list[np.ndarray]:
    """Run batched anisotropic box-delta inference with exact HFlip TTA."""
    model.eval()
    ds = PositiveBoxDataset(records, top_k=top_k, expand=expand, train=False, zero_ir=zero_ir)
    loader_kw = {
        "batch_size": img_batch,
        "shuffle": False,
        "num_workers": workers,
        "collate_fn": collate_box_images,
        "pin_memory": True,
    }
    if workers > 0:
        loader_kw["worker_init_fn"] = _worker_init_fn
        loader_kw["prefetch_factor"] = 1
    loader = DataLoader(ds, **loader_kw)
    out_per_img: list[np.ndarray] = [None] * len(records)

    for batch in loader:
        crops = batch["crops"]
        n_tot = len(crops)
        if n_tot == 0:
            for ii in batch["img_indices"]:
                out_per_img[ii] = np.zeros((0, 4), dtype=np.float32)
            continue

        chunks = []
        for s in range(0, n_tot, max_crop_batch):
            e = min(n_tot, s + max_crop_batch)
            crops_g = crops[s:e].cuda(non_blocking=True)
            geoms_g = batch["geoms"][s:e].cuda(non_blocking=True)
            cls_g = batch["cls_ids"][s:e].cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d1 = forward_bucketed(model, crops_g, geoms_g, cls_g).float()
                if use_hflip_tta:
                    d2 = forward_bucketed(model, torch.flip(crops_g, dims=[-1]), geoms_g, cls_g).float()
                    d2_unflip = torch.stack([-d2[:, 2], d2[:, 1], -d2[:, 0], d2[:, 3]], dim=-1)
                    d1 = 0.5 * (d1 + d2_unflip)
            chunks.append(d1.detach().cpu().numpy())

        d_np = np.concatenate(chunks, axis=0)
        offset = 0
        for ii, cnt in zip(batch["img_indices"], batch["counts"]):
            out_per_img[ii] = d_np[offset : offset + cnt]
            offset += cnt

    return out_per_img


def eval_box_deltas_on_records(
    records: list[dict],
    deltas_list: list[np.ndarray],
    beta: float,
) -> tuple[dict, dict, float, dict]:
    """Evaluate pure box refinement (scores untouched) + parameter-free loose/tight TP IoU shift."""
    blended = []
    loose_shift, tight_shift, all_shift = [], [], []
    for rec, d in zip(records, deltas_list):
        pr = rec["preds"].copy()
        nk = len(d)
        if nk > 0 and len(pr) > 0 and beta > 0.0:
            old_b = pr[:nk, :4].copy()
            new_b = apply_box_delta_np(old_b, d, rec["hw"], beta=beta, preserve_min_max_side=12.0)
            pr[:nk, :4] = new_b

            # Parameter-free TP IoU shift diagnostic
            if len(rec["gt"]) > 0:
                ip_m = _overlap(old_b, rec["gt"])
                iq_m = _overlap(new_b, rec["gt"])
                gt_c = rec["gt_cls"].astype(np.int64)
                pr_c = pr[:nk, 5].astype(np.int64)
                for j in range(nk):
                    cm = gt_c == pr_c[j]
                    if not np.any(cm):
                        continue
                    gidx = np.where(cm)[0]
                    bi = int(gidx[int(np.argmax(ip_m[j, gidx]))])
                    ip, iq = float(ip_m[j, bi]), float(iq_m[j, bi])
                    if ip >= 0.50:
                        all_shift.append(iq - ip)
                        if ip < 0.75:
                            loose_shift.append(iq - ip)
                        elif ip >= 0.80:
                            tight_shift.append(iq - ip)
        blended.append(apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100))

    ev_recs = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": p, "sub": r["sub"]} for r, p in zip(records, blended)]
    m = compute_metrics(ev_recs)
    nt = round(float(np.mean([m["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"])), 5)
    iou_diag = {
        "all_tp_shift": round(float(np.mean(all_shift)) if all_shift else 0.0, 5),
        "loose_shift": round(float(np.mean(loose_shift)) if loose_shift else 0.0, 5),
        "tight_shift": round(float(np.mean(tight_shift)) if tight_shift else 0.0, 5),
    }
    return m, summarize(m), nt, iou_diag


def train_one_fold(
    fold: int,
    oof_props: dict[int, list[dict]],
    run_root: Path,
    backbone_name: str = "convnext_small",
    epochs: int = 12,
    img_batch: int = 4,
    grad_accum: int = 2,
    eval_img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
    lr_backbone: float = 5e-5,
    lr_head: float = 5e-4,
    top_k: int = 60,
    expand: float = ANISO_EXPAND,
    seed: int = 20261217,
) -> dict:
    seed_everything(seed + fold * 101)
    fold_dir = run_root / f"f{fold}"
    wt_dir = run_root / "weights"
    fold_dir.mkdir(parents=True, exist_ok=True)
    wt_dir.mkdir(parents=True, exist_ok=True)

    train_recs = [r for k in range(5) if k != fold for r in oof_props[k]]
    val_recs = oof_props[fold]

    zero_val = [np.zeros((0, 4), dtype=np.float32) for _ in val_recs]
    _, s_base, nt_base, _ = eval_box_deltas_on_records(val_recs, zero_val, beta=0.0)
    print(
        f"\n=== [PureBoxRefiner Fold {fold}] Baseline 3-Fam OOF: {s_base} | no_tri={nt_base:.5f} "
        f"(train={len(train_recs)}, val={len(val_recs)}, top_k={top_k}, expand={expand}) ===",
        flush=True,
    )

    train_ds = PositiveBoxDataset(
        train_recs,
        top_k=top_k,
        expand=expand,
        pos_iou_thr=0.45,
        max_real_pos_per_img=30,
        jitter_per_gt=2,
        max_jitter_per_img=16,
        tight_gt_prob=0.15,
        train=True,
        ir_drop_p=0.15,
        seed=seed + fold * 1009,
    )
    loader_kw = {
        "batch_size": img_batch,
        "shuffle": True,
        "num_workers": workers,
        "collate_fn": collate_box_images,
        "pin_memory": True,
        "drop_last": False,
    }
    if workers > 0:
        loader_kw["worker_init_fn"] = _worker_init_fn
        loader_kw["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, **loader_kw)

    model = PureBoxRefiner(backbone_name=backbone_name, pretrained=True, num_classes=NUM_CLASSES).cuda()

    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("features.") and ".aux_conv." not in name:
            bb_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=1e-2,
    )
    total_steps = max(1, epochs * math.ceil(len(train_loader) / max(1, grad_accum)))
    warmup_steps = max(10, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _save_ckpt(path: Path, ep: int, val_score: float) -> None:
        tmp = path.with_suffix(".pt.tmp")
        bf16_sd = {
            k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()
        }
        torch.save(
            {
                "epoch": ep,
                "fold": fold,
                "backbone": backbone_name,
                "top_k": top_k,
                "expand": expand,
                "val_monitor": float(val_score),
                "model_state_dict": bf16_sd,
            },
            tmp,
        )
        os.replace(tmp, path)

    best_mon = -1e9
    history = []

    for ep in range(1, epochs + 1):
        t0 = monotonic()
        train_ds.set_epoch(ep)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        sum_tot = sum_giou = sum_sl1 = 0.0
        n_batches = 0
        accum_cnt = 0

        for step_i, batch in enumerate(train_loader):
            crops = batch["crops"]
            if len(crops) == 0:
                continue
            crops_g = crops.cuda(non_blocking=True)
            geoms_g = batch["geoms"].cuda(non_blocking=True)
            cls_g = batch["cls_ids"].cuda(non_blocking=True)
            batch_g = {
                "prop_boxes": batch["prop_boxes"].cuda(non_blocking=True),
                "gt_boxes": batch["gt_boxes"].cuda(non_blocking=True),
                "delta_tgt": batch["delta_tgt"].cuda(non_blocking=True),
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                delta = forward_bucketed(model, crops_g, geoms_g, cls_g)
                loss, st = compute_pure_box_loss(delta, batch_g)

            (loss / float(grad_accum)).backward()
            accum_cnt += 1
            sum_tot += st["tot"]
            sum_giou += st["giou"]
            sum_sl1 += st["sl1"]
            n_batches += 1

            is_last = (step_i + 1) == len(train_loader)
            if accum_cnt >= grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                accum_cnt = 0

        # Scale-free per-epoch validation monitor: track beta=0.30, 0.50, 0.80 + loose/tight IoU shift
        val_d_fast = predict_box_records(
            model,
            val_recs,
            top_k=top_k,
            expand=expand,
            img_batch=eval_img_batch,
            max_crop_batch=max_crop_batch,
            workers=workers,
            use_hflip_tta=False,
        )
        _, s30, nt30, d30 = eval_box_deltas_on_records(val_recs, val_d_fast, beta=0.30)
        _, s60, nt60, d60 = eval_box_deltas_on_records(val_recs, val_d_fast, beta=0.60)
        _, s100, _, d100 = eval_box_deltas_on_records(val_recs, val_d_fast, beta=1.00)
        dt = monotonic() - t0
        nb = max(1, n_batches)

        # Track best by peak of (s30, s60, s100) so monitor never misses a better epoch due to fixed beta
        mon_val = max(s30["mAP50-95"], s60["mAP50-95"], s100["mAP50-95"])
        rec_ep = {
            "epoch": ep,
            "loss_tot": round(sum_tot / nb, 4),
            "loss_giou": round(sum_giou / nb, 4),
            "loss_sl1": round(sum_sl1 / nb, 4),
            "b30": {**s30, "nt": nt30, **d30},
            "b60": {**s60, "nt": nt60, **d60},
            "b100": {**s100, **d100},
            "sec": round(dt, 1),
        }
        history.append(rec_ep)

        tag = ""
        if mon_val > best_mon:
            best_mon = mon_val
            _save_ckpt(wt_dir / f"f{fold}_best.pt", ep, best_mon)
            tag = " *BEST*"
        _save_ckpt(wt_dir / f"f{fold}_last.pt", ep, mon_val)

        print(
            f"  [Box F{fold}] Ep {ep:02d}/{epochs} | loss={rec_ep['loss_tot']:.4f} (giou={rec_ep['loss_giou']:.3f} sl1={rec_ep['loss_sl1']:.4f}) | "
            f"b=.30:{s30['mAP50-95']:.5f}(75={s30['mAP75']:.4f}) | "
            f"b=.60:{s60['mAP50-95']:.5f}(75={s60['mAP75']:.4f} dIoU={d60['all_tp_shift']:+.4f} L={d60['loose_shift']:+.4f} T={d60['tight_shift']:+.4f}) | "
            f"b=1.0:{s100['mAP50-95']:.5f} | {dt:.1f}s{tag}",
            flush=True,
        )

    (fold_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    # Full HFlip-TTA validation evaluation on both last.pt and best.pt
    ck_last = _load_ckpt_weights_fp32(wt_dir / f"f{fold}_last.pt")
    model.load_state_dict(ck_last["model_state_dict"], strict=True)
    last_d = predict_box_records(model, val_recs, top_k=top_k, expand=expand, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True)
    noir_d = predict_box_records(model, val_recs, top_k=top_k, expand=expand, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True, zero_ir=True)

    ck_best = _load_ckpt_weights_fp32(wt_dir / f"f{fold}_best.pt")
    model.load_state_dict(ck_best["model_state_dict"], strict=True)
    best_d = predict_box_records(model, val_recs, top_k=top_k, expand=expand, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True)

    with open(fold_dir / "val_box_deltas_last.pkl", "wb") as f:
        pickle.dump({"fold": fold, "ckpt": "last", "epoch": ck_last["epoch"], "stems": [r["stem"] for r in val_recs], "deltas": last_d}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(fold_dir / "val_box_deltas_best.pkl", "wb") as f:
        pickle.dump({"fold": fold, "ckpt": "best", "epoch": ck_best["epoch"], "stems": [r["stem"] for r in val_recs], "deltas": best_d}, f, protocol=pickle.HIGHEST_PROTOCOL)

    beta_grid = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00)
    sweep_last = []
    best_entry = None
    best_m_obj = None
    for b in beta_grid:
        m_b, s_b, nt_b, diag_b = eval_box_deltas_on_records(val_recs, last_d, beta=b)
        entry = {"beta": b, **s_b, "no_tri": nt_b, "gain": round(s_b["mAP50-95"] - s_base["mAP50-95"], 5), **diag_b}
        sweep_last.append(entry)
        if best_entry is None or entry["mAP50-95"] > best_entry["mAP50-95"]:
            best_entry = entry
            best_m_obj = m_b

    b_opt = best_entry["beta"]
    _, s_best_ck, nt_best_ck, diag_best = eval_box_deltas_on_records(val_recs, best_d, beta=b_opt)
    _, s_noir, nt_noir, _ = eval_box_deltas_on_records(val_recs, noir_d, beta=b_opt)

    report = {
        "fold": fold,
        "backbone": backbone_name,
        "top_k": top_k,
        "expand": expand,
        "best_epoch": int(ck_best["epoch"]),
        "last_epoch": int(ck_last["epoch"]),
        "base": {**s_base, "no_tri": nt_base},
        "best_beta_last": best_entry,
        "sweep_last": sweep_last,
        "best_ckpt_at_opt_beta": {**s_best_ck, "no_tri": nt_best_ck, "gain": round(s_best_ck["mAP50-95"] - s_base["mAP50-95"], 5), **diag_best},
        "zero_ir_at_opt_beta": {**s_noir, "no_tri": nt_noir, "ir_gain": round(best_entry["mAP50-95"] - s_noir["mAP50-95"], 5)},
        "per_class_opt": {c: round(best_m_obj["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"], 4) for c in CLASS_NAMES},
    }
    (fold_dir / "ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [PureBoxRefiner Fold {fold} Ablation Summary] ===\n{json.dumps(report, indent=2)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return report


def run_dry_run(run_root: Path, backbone_name: str = "convnext_small", top_k: int = 60, img_batch: int = 4) -> None:
    """Mandatory Stage-0 end-to-end verification: exact anisotropic HFlip symmetry, GPU bf16 peak VRAM, ckpt, TTA, zip."""
    print(f"=== [DRY-RUN PureBoxRefiner backbone={backbone_name} img_batch={img_batch}] ===", flush=True)
    t0 = monotonic()

    # 1. Exact anisotropic fractional-center HFlip geometric symmetry check
    rng_np = np.random.default_rng(42)
    dummy_rgb = rng_np.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
    dummy_ir = rng_np.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
    box = np.array([100.3, 200.7, 141.9, 325.2], dtype=np.float32)  # tall person-like box, fractional center
    gt = np.array([103.1, 204.2, 139.5, 319.8], dtype=np.float32)
    crop, geom, axis_x, box_c = extract_7ch_aniso_crop(dummy_rgb, dummy_ir, box)
    assert crop.shape == (7, CROP_SIZE, CROP_SIZE) and geom.shape == (GEOM_DIM,)

    x1, y1, x2, y2, ix0, iy0, cw_int, ch_int = crop_aniso_bounds(box, (1080, 1920))
    box_mir = mirror_box_x(box_c, axis_x)
    gt_mir = mirror_box_x(gt, axis_x)
    sx, sy = float(CROP_SIZE) / float(cw_int), float(CROP_SIZE) / float(ch_int)
    mx1_m = int(np.clip(round((box_mir[0] - ix0) * sx), 0, CROP_SIZE - 1))
    mx2_m = int(np.clip(round((box_mir[2] - ix0) * sx), mx1_m + 1, CROP_SIZE))
    my1_m = int(np.clip(round((y1 - iy0) * sy), 0, CROP_SIZE - 1))
    my2_m = int(np.clip(round((y2 - iy0) * sy), my1_m + 1, CROP_SIZE))
    expected_mask_mir = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    expected_mask_mir[my1_m:my2_m, mx1_m:mx2_m] = 1.0
    assert np.array_equal(crop[6, :, ::-1], expected_mask_mir), "Anisotropic HFlip mask mismatch!"
    d = compute_box_delta(box_c, gt)
    d_mir = compute_box_delta(box_mir, gt_mir)
    assert np.allclose(flip_delta_x(d), d_mir, atol=1e-5), f"Anisotropic HFlip delta mismatch: {flip_delta_x(d)} vs {d_mir}"

    # 2. Model build, zero-init checks, GPU bf16 peak (img_batch * 36 worst-case positive+jitter crops)
    model = PureBoxRefiner(backbone_name=backbone_name, pretrained=True, num_classes=NUM_CLASSES).cuda()
    assert float(model.features[0][0].aux_conv.weight.detach().abs().max()) == 0.0, "aux_conv not zero-init!"
    assert float(model.box_head[-1].weight.detach().abs().max()) < 0.01, "box_head not near-zero init!"

    bs = 192  # exact top bucket size (hard upper bound >= img_batch * 46 = 184)
    torch.cuda.reset_peak_memory_stats()
    crops_t = torch.randn(bs, 7, CROP_SIZE, CROP_SIZE, device="cuda")
    crops_t[:, 6] = 0.0
    crops_t[:, 6, 42:182, 42:182] = 1.0
    geoms_t = torch.randn(bs, GEOM_DIM, device="cuda")
    cls_t = torch.randint(0, NUM_CLASSES, (bs,), device="cuda")
    batch_g = {
        "prop_boxes": torch.tensor([[100.0, 100.0, 150.0, 220.0]], device="cuda").repeat(bs, 1),
        "gt_boxes": torch.tensor([[105.0, 102.0, 148.0, 225.0]], device="cuda").repeat(bs, 1),
        "delta_tgt": torch.full((bs, 4), 0.05, device="cuda"),
    }
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_d = model(crops_t, geoms_t, cls_t)
        loss, st = compute_pure_box_loss(out_d, batch_g)
    assert torch.isfinite(loss), f"Non-finite loss: {st}"
    loss.backward()
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    g_rgb = float(model.features[0][0].rgb_conv.weight.grad.abs().sum())
    g_ir = float(model.features[0][0].aux_conv.weight.grad[:, :3].abs().sum())
    g_msk = float(model.features[0][0].aux_conv.weight.grad[:, 3:4].abs().sum())
    g_box = float(model.box_head[-1].weight.grad.abs().sum())
    assert g_rgb > 0 and g_ir > 0 and g_msk > 0 and g_box > 0
    print(
        f"  [DRY-RUN PEAK OK] bs={bs} | peak_VRAM={vram_gb:.2f} GB | loss={st} | "
        f"grads(rgb={g_rgb:.2e}, ir={g_ir:.2e}, mask={g_msk:.2e}, box={g_box:.2e})",
        flush=True,
    )

    # 3. Checkpoint bf16 save -> weights_only=True reload + end-to-end TTA & zip check
    run_root.mkdir(parents=True, exist_ok=True)
    tmp_ck = run_root / "_dry_run_box.pt"
    bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    torch.save({"epoch": 1, "backbone": backbone_name, "top_k": top_k, "model_state_dict": bf16_sd}, tmp_ck)
    reloaded = _load_ckpt_weights_fp32(tmp_ck)
    model.load_state_dict(reloaded["model_state_dict"], strict=True)
    tmp_ck.unlink(missing_ok=True)

    vis_dir = ROOT / "data/Train2000/visible"
    sample_imgs = (sorted(vis_dir.glob("*.png")) + sorted(vis_dir.glob("*.jpg")))[:2]
    fake_recs = []
    for si, p in enumerate(sample_imgs):
        rgb0, _ = read_rgb_ir_arrays(p)
        h, w = rgb0.shape[:2]
        if si == 0:
            pr = np.array([[50.3, 50.7, 150.9, 180.2, 0.6, 0]], dtype=np.float32)
            gt_a = np.array([[54.0, 52.0, 148.0, 178.0]], dtype=np.float32)
            gt_c = np.array([0], dtype=np.int64)
        else:
            pr = np.zeros((0, 6), dtype=np.float32)
            gt_a = np.zeros((0, 4), dtype=np.float32)
            gt_c = np.zeros((0,), dtype=np.int64)
        fake_recs.append(
            {
                "stem": p.stem,
                "hw": (h, w),
                "vis_relpath": p.relative_to(ROOT).as_posix(),
                "preds": pr,
                "max_iou": np.full((len(pr),), 0.85, dtype=np.float32),
                "best_gt": gt_a[: len(pr)],
                "gt": gt_a,
                "gt_cls": gt_c,
                "tiny": np.zeros((len(gt_a),), dtype=bool),
                "sub": "png" if p.suffix.lower() == ".png" else "jpg",
            }
        )

    ds_tr = PositiveBoxDataset(fake_recs, top_k=top_k, train=True)
    ds_tr.set_epoch(1)
    it0 = ds_tr[0]
    for j in range(len(it0["prop_boxes"])):
        d_chk = compute_box_delta(it0["prop_boxes"][j].numpy(), it0["gt_boxes"][j].numpy())
        assert np.allclose(it0["delta_tgt"][j].numpy(), d_chk, atol=1e-5), "Train delta invariant failed!"

    d_outs = predict_box_records(model, fake_recs, top_k=top_k, img_batch=2, max_crop_batch=1, workers=2, use_hflip_tta=True)
    blended = [apply_export_postproc(r["preds"], min_side=12.0, nms_iou=0.85, max_det=100) for r in fake_recs]
    dry_zip_dir = run_root / "_dry_run_zip"
    zrep = write_submission_zip(fake_recs, blended, dry_zip_dir, expected_count=len(fake_recs))
    (dry_zip_dir / "results.zip").unlink(missing_ok=True)
    dry_zip_dir.rmdir()
    print(f"  [DRY-RUN CKPT + TRAIN_DS + TTA + ZIP OK] imgs={len(fake_recs)} | empty={zrep['empty_files']} | boxes={zrep['boxes']}", flush=True)
    print(f"=== [DRY-RUN PASSED] in {monotonic()-t0:.1f}s ===", flush=True)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dry_run", "train"), required=True)
    ap.add_argument("--run-root", type=Path, default=ROOT / "runs/1217_pure_box_cxs")
    ap.add_argument("--proposals-oof", type=Path, default=ROOT / "runs/1217_roi_refiner_cxs/proposals_oof_3fam.pkl")
    ap.add_argument("--backbone", choices=("convnext_small", "convnext_base"), default="convnext_small")
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--img-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-img-batch", type=int, default=4)
    ap.add_argument("--max-crop-batch", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--expand", type=float, default=ANISO_EXPAND)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    torch.set_num_threads(4)
    args.run_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "dry_run":
        run_dry_run(args.run_root, backbone_name=args.backbone, top_k=args.top_k, img_batch=args.img_batch)
        return

    cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.run_root / "resolved.yaml").write_text(yaml.safe_dump(cfg_dump, sort_keys=False), encoding="utf-8")

    assert args.proposals_oof.is_file(), f"Missing OOF proposals cache: {args.proposals_oof}"
    with open(args.proposals_oof, "rb") as f:
        oof_props = pickle.load(f)

    for k in args.folds:
        train_one_fold(
            fold=k,
            oof_props=oof_props,
            run_root=args.run_root,
            backbone_name=args.backbone,
            epochs=args.epochs,
            img_batch=args.img_batch,
            grad_accum=args.grad_accum,
            eval_img_batch=args.eval_img_batch,
            max_crop_batch=args.max_crop_batch,
            workers=args.workers,
            lr_backbone=args.lr_backbone,
            lr_head=args.lr_head,
            top_k=args.top_k,
            expand=args.expand,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
