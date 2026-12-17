#!/usr/bin/env python3
"""PRML Multimodal Detection - Decoupled Pure Score & Ranking Refiner (ScoreRankRefiner).

Addresses the three structural conflicts found in the coupled ROI refiner (v1):
  1. Task conflict: Removes box-offset regression & synthetic jittered GTs completely so the
     visual backbone focuses 100% on semantic verification + continuous IoU/COCO quality ranking.
  2. Label contradiction (18.7% of visually-positive proposals): Drops greedy 1-to-1 `y_coco_q`
     duplicate suppression from visual supervision (which Sub-Oracle S2 proved hurts -0.0028 mAP).
     Supervises strictly on objective, contradiction-free visual truth:
       - 13-class posterior (12 foreground classes + BG=12), independent of claimed `cls_id`
       - Continuous same-class IoU (`y_iou`) and exact 10-threshold COCO quality (`y_q10`)
       - Dedicated `rank_logit` trained with in-batch cross-image + within-image same-class
         Pairwise Ranking Loss (RankNet weighted by quality margin).
  3. Background dilution on elongated targets: Replaces global 7x7 average pooling with
     Mask-Guided Dual Pooling on fused Stride-16 (14x14) + Stride-32 (7x7->14x14) features:
     [f_gap, f_in (inside mask), f_ctx (context ring), f_in - f_ctx (boundary contrast)].
  4. Prior leakage / shortcutting: Visual network NEVER takes Stage-1 tabular priors; outer
     calibration/blending is completely decoupled (zero `prior_drop` gradient corruption).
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
    CLASS_NAMES,
    CROP_SIZE,
    GEOM_DIM,
    PRIOR_DIM,
    DualRGBIRMaskStem,
    _load_ckpt_weights_fp32,
    _overlap,
    _worker_init_fn,
    apply_export_postproc,
    compute_metrics,
    extract_7ch_roi_crop,
    read_rgb_ir_arrays,
    resolve_vis_path,
    seed_everything,
    summarize,
    write_submission_zip,
)

NUM_CLASSES = len(CLASS_NAMES)
BG_CLASS = NUM_CLASSES  # 12
COCO_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)
RANKER_CONTEXT_SCALE = 1.5


def compute_pure_visual_targets(
    preds: np.ndarray,
    gt: np.ndarray,
    gt_cls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute objective, contradiction-free visual targets for each proposal.

    Returns:
      - y_cls: (N,) int64 in {0..11, BG=12}. If same-class IoU >= 0.50 -> claimed class;
        else if any-class IoU >= 0.50 -> best overlapping GT's true class; else -> BG (12).
      - y_iou: (N,) float32 in [0, 1], max IoU against same-class GT boxes.
      - y_q10: (N,) float32 in [0, 1], exact COCO 10-threshold expected TP quality of `y_iou`.
    """
    n = len(preds)
    y_cls = np.full((n,), BG_CLASS, dtype=np.int64)
    y_iou = np.zeros((n,), dtype=np.float32)
    y_q10 = np.zeros((n,), dtype=np.float32)
    if n == 0 or len(gt) == 0:
        return y_cls, y_iou, y_q10

    ious = _overlap(preds[:, :4], gt)  # (N, G)
    gt_cls_i = gt_cls.astype(np.int64)
    prop_cls_i = preds[:, 5].astype(np.int64)

    for i in range(n):
        ci = int(prop_cls_i[i])
        row = ious[i]
        same_mask = gt_cls_i == ci
        same_iou = float(row[same_mask].max()) if np.any(same_mask) else 0.0
        y_iou[i] = float(np.clip(same_iou, 0.0, 1.0))
        y_q10[i] = float((y_iou[i] >= COCO_THRESHOLDS).mean())
        if same_iou >= 0.50:
            y_cls[i] = ci
        else:
            best_gi = int(np.argmax(row))
            if float(row[best_gi]) >= 0.50:
                y_cls[i] = int(gt_cls_i[best_gi])
            else:
                y_cls[i] = BG_CLASS

    return y_cls, y_iou, y_q10


class PureProposalRankDataset(Dataset):
    """Image-grouped real OOF proposal dataset (zero synthetic jitter, zero prior inputs)."""

    def __init__(
        self,
        records: list[dict],
        top_k: int = 60,
        context_scale: float = RANKER_CONTEXT_SCALE,
        train: bool = True,
        ir_drop_p: float = 0.15,
        zero_ir: bool = False,
        seed: int = 20261217,
    ):
        self.records = records
        self.top_k = int(top_k)
        self.context_scale = float(context_scale)
        self.train = bool(train)
        self.ir_drop_p = float(ir_drop_p) if train else 0.0
        self.zero_ir = bool(zero_ir)
        self.seed = int(seed)
        self.epoch = 0

        # Precompute contradiction-free targets once on CPU (<0.2s for 2,000 images)
        self.targets: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
        for rec in records:
            if "gt" in rec and "gt_cls" in rec:
                pr = rec["preds"][: self.top_k]
                self.targets.append(compute_pure_visual_targets(pr, rec["gt"], rec["gt_cls"]))
            else:
                self.targets.append(None)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        rgb, ir = read_rgb_ir_arrays(resolve_vis_path(rec))
        preds = rec["preds"][: self.top_k]
        n = len(preds)

        if n == 0:
            return {
                "img_idx": idx,
                "crops": torch.zeros((0, 7, CROP_SIZE, CROP_SIZE), dtype=torch.float32),
                "geoms": torch.zeros((0, GEOM_DIM), dtype=torch.float32),
                "cls_ids": torch.zeros((0,), dtype=torch.long),
                "y_cls": torch.zeros((0,), dtype=torch.long),
                "y_iou": torch.zeros((0,), dtype=torch.float32),
                "y_q10": torch.zeros((0,), dtype=torch.float32),
            }

        rng = random.Random(self.seed + self.epoch * 100003 + idx * 97)
        drop_ir = self.zero_ir or (self.train and rng.random() < self.ir_drop_p)

        crops, geoms, cls_ids = [], [], []
        for j in range(n):
            crop, geom, _, _ = extract_7ch_roi_crop(
                rgb,
                ir,
                preds[j, :4],
                crop_size=CROP_SIZE,
                context_scale=self.context_scale,
                zero_ir=drop_ir,
            )
            if self.train and rng.random() < 0.5:
                crop = crop[:, :, ::-1].copy()
            crops.append(crop)
            geoms.append(geom)
            cls_ids.append(int(preds[j, 5]))

        tgt = self.targets[idx]
        if tgt is not None:
            y_cls_arr, y_iou_arr, y_q10_arr = tgt
        else:
            y_cls_arr = np.full((n,), BG_CLASS, dtype=np.int64)
            y_iou_arr = np.zeros((n,), dtype=np.float32)
            y_q10_arr = np.zeros((n,), dtype=np.float32)

        return {
            "img_idx": idx,
            "crops": torch.from_numpy(np.stack(crops, axis=0)),
            "geoms": torch.from_numpy(np.stack(geoms, axis=0)),
            "cls_ids": torch.tensor(cls_ids, dtype=torch.long),
            "y_cls": torch.from_numpy(y_cls_arr.copy()),
            "y_iou": torch.from_numpy(y_iou_arr.copy()),
            "y_q10": torch.from_numpy(y_q10_arr.copy()),
        }


def collate_rank_images(batch: list[dict]) -> dict:
    keys = ("crops", "geoms", "cls_ids", "y_cls", "y_iou", "y_q10")
    out = {k: torch.cat([b[k] for b in batch], dim=0) for k in keys}
    out["img_indices"] = [b["img_idx"] for b in batch]
    out["counts"] = [int(b["crops"].shape[0]) for b in batch]
    return out


class ScoreRankRefiner(nn.Module):
    """Pure visual quality & ranking refiner with Mask-Guided Dual Pooling (no priors, no box head)."""

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        stochastic_depth_prob: float = 0.20,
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
        elif backbone_name == "convnext_large":
            weights = tv_models.ConvNeXt_Large_Weights.DEFAULT if pretrained else None
            net = tv_models.convnext_large(weights=weights, stochastic_depth_prob=stochastic_depth_prob)
            feat_dim = 1536
        else:
            raise ValueError(f"Unsupported backbone_name={backbone_name!r}")

        # Decoupled 7-channel stem: RGB retains exact ImageNet weights & lr_backbone; IR+Mask zero-init & lr_head
        net.features[0][0] = DualRGBIRMaskStem(net.features[0][0])

        self.features = net.features
        self.avgpool = net.avgpool
        self.gap_norm = nn.LayerNorm(feat_dim)

        # Fuse Stage-3 (14x14, Stride-16) and Stage-4 (7x7 -> 14x14, Stride-32) for Mask-Guided Dual Pooling
        s3_dim = feat_dim // 2
        fpn_dim = 256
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
        self.in_norm = nn.LayerNorm(fpn_dim)
        self.ctx_norm = nn.LayerNorm(fpn_dim)
        self.diff_norm = nn.LayerNorm(fpn_dim)

        # Class-agnostic representation: [f_gap, f_in, f_ctx, f_in - f_ctx, geom]
        base_dim = feat_dim + 3 * fpn_dim + GEOM_DIM

        # 13-class verification head (12 foreground classes + BG=12); intentionally blind to claimed cls_id
        self.cls_head = nn.Sequential(
            nn.Linear(base_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(384, num_classes + 1),
        )

        # Claimed-class quality & ranking head: [base_feat, cls_emb] -> (iou_logit, q10_logit, rank_logit)
        self.cls_emb = nn.Embedding(num_classes, 32)
        self.qual_head = nn.Sequential(
            nn.Linear(base_dim + 32, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(384, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, crops: torch.Tensor, geoms: torch.Tensor, cls_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.features[0](crops)
        x = self.features[1](x)
        x = self.features[2](x)
        x = self.features[3](x)
        x = self.features[4](x)
        f_s3 = self.features[5](x)  # (N, C/2, 14, 14)
        x = self.features[6](f_s3)
        f_s4 = self.features[7](x)  # (N, C, 7, 7)

        f_gap = self.gap_norm(self.avgpool(f_s4).flatten(1))

        p3 = self.lat_s3(f_s3)
        p4 = F.interpolate(self.lat_s4(f_s4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
        f14 = self.fuse_14(torch.cat([p3, p4], dim=1))  # (N, 256, 14, 14)

        # Mask-Guided Dual Pooling in fp32 for exact normalization stability under bf16 autocast
        mask_14 = F.adaptive_avg_pool2d(crops[:, 6:7].float(), output_size=f14.shape[-2:]).clamp(0.0, 1.0)
        f14_f = f14.float()
        w_in_sum = mask_14.sum(dim=(2, 3)).clamp(min=1e-4)
        w_ctx = 1.0 - mask_14
        w_ctx_sum = w_ctx.sum(dim=(2, 3)).clamp(min=1e-4)

        f_in = ((f14_f * mask_14).sum(dim=(2, 3)) / w_in_sum).to(f_gap.dtype)
        f_ctx = ((f14_f * w_ctx).sum(dim=(2, 3)) / w_ctx_sum).to(f_gap.dtype)
        f_diff = f_in - f_ctx

        base_f = torch.cat(
            [f_gap, self.in_norm(f_in), self.ctx_norm(f_ctx), self.diff_norm(f_diff), geoms.to(f_gap.dtype)],
            dim=-1,
        )

        cls_logits = self.cls_head(base_f)
        ce = self.cls_emb(cls_ids)
        q_out = self.qual_head(torch.cat([base_f, ce], dim=-1))

        return {
            "cls_logits": cls_logits,
            "iou_logit": q_out[:, 0],
            "q10_logit": q_out[:, 1],
            "rank_logit": q_out[:, 2],
        }


def compute_ranker_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    pair_margin_min: float = 0.09,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pointwise global calibration + in-batch same-class weighted Pairwise Ranking Loss."""
    cls_ids = batch["cls_ids"].long()
    y_cls = batch["y_cls"].long()
    y_iou = batch["y_iou"].float().clamp(0.0, 1.0)
    y_q10 = batch["y_q10"].float().clamp(0.0, 1.0)

    cls_logits = out["cls_logits"].float()
    iou_logit = out["iou_logit"].float()
    q10_logit = out["q10_logit"].float()
    rank_logit = out["rank_logit"].float()

    loss_cls = F.cross_entropy(cls_logits, y_cls)
    loss_iou = F.smooth_l1_loss(torch.sigmoid(iou_logit), y_iou, beta=0.05)
    loss_q10 = F.binary_cross_entropy_with_logits(q10_logit, y_q10)
    loss_rank_bce = F.binary_cross_entropy_with_logits(rank_logit, y_q10)

    # In-batch same-class Pairwise Ranking Loss macro-averaged across active classes
    # (prevents high-count classes like person/car from drowning out rare classes like ball/uav/tricycle)
    same_cls = cls_ids[:, None] == cls_ids[None, :]
    q_diff = y_q10[:, None] - y_q10[None, :]
    valid_pair = same_cls & (q_diff > pair_margin_min)
    if bool(valid_pair.any()):
        s_diff = rank_logit[:, None] - rank_logit[None, :]
        cls_losses = []
        n_pairs = 0
        for c in torch.unique(cls_ids):
            c_mask = valid_pair & (cls_ids[:, None] == c)
            if bool(c_mask.any()):
                w_c = q_diff[c_mask]
                cls_losses.append((w_c * F.softplus(-s_diff[c_mask])).sum() / w_c.sum().clamp(min=1e-4))
                n_pairs += int(c_mask.sum().item())
        loss_pair = torch.stack(cls_losses).mean() if cls_losses else rank_logit.new_zeros((), dtype=torch.float32)
    else:
        loss_pair = rank_logit.new_zeros((), dtype=torch.float32)
        n_pairs = 0

    total = loss_cls + 1.5 * loss_q10 + 1.0 * loss_iou + 0.5 * loss_rank_bce + 1.0 * loss_pair
    stats = {
        "tot": float(total.detach()),
        "cls": float(loss_cls.detach()),
        "q10": float(loss_q10.detach()),
        "iou": float(loss_iou.detach()),
        "pair": float(loss_pair.detach()),
        "n_pairs": float(n_pairs),
    }
    return total, stats


@torch.no_grad()
def predict_rank_records(
    model: nn.Module,
    records: list[dict],
    top_k: int = 60,
    context_scale: float = RANKER_CONTEXT_SCALE,
    img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
    use_hflip_tta: bool = True,
    zero_ir: bool = False,
) -> list[dict]:
    """Run memory-bounded batched pure visual scoring inference with optional HFlip TTA."""
    model.eval()
    ds = PureProposalRankDataset(
        records,
        top_k=top_k,
        context_scale=context_scale,
        train=False,
        zero_ir=zero_ir,
    )
    loader_kw = {
        "batch_size": img_batch,
        "shuffle": False,
        "num_workers": workers,
        "collate_fn": collate_rank_images,
        "pin_memory": True,
    }
    if workers > 0:
        loader_kw["worker_init_fn"] = _worker_init_fn
        loader_kw["prefetch_factor"] = 1
    loader = DataLoader(ds, **loader_kw)
    out_per_img: list[dict] = [None] * len(records)

    for batch in loader:
        crops = batch["crops"]
        n_tot = len(crops)
        if n_tot == 0:
            for ii in batch["img_indices"]:
                out_per_img[ii] = {
                    "p_same": np.zeros((0,), dtype=np.float32),
                    "p_bg": np.zeros((0,), dtype=np.float32),
                    "p_wrong_max": np.zeros((0,), dtype=np.float32),
                    "p_iou": np.zeros((0,), dtype=np.float32),
                    "p_q10": np.zeros((0,), dtype=np.float32),
                    "rank_logit": np.zeros((0,), dtype=np.float32),
                }
            continue

        ps_c, pb_c, pw_c, pi_c, pq_c, pr_c = [], [], [], [], [], []
        for s in range(0, n_tot, max_crop_batch):
            e = min(n_tot, s + max_crop_batch)
            crops_g = crops[s:e].cuda(non_blocking=True)
            geoms_g = batch["geoms"][s:e].cuda(non_blocking=True)
            cls_g = batch["cls_ids"][s:e].cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1 = model(crops_g, geoms_g, cls_g)
                cls_probs = F.softmax(o1["cls_logits"].float(), dim=-1)
                p_iou = torch.sigmoid(o1["iou_logit"].float())
                p_q10 = torch.sigmoid(o1["q10_logit"].float())
                r_logit = o1["rank_logit"].float()
                if use_hflip_tta:
                    o2 = model(torch.flip(crops_g, dims=[-1]), geoms_g, cls_g)
                    cls_probs = 0.5 * (cls_probs + F.softmax(o2["cls_logits"].float(), dim=-1))
                    p_iou = 0.5 * (p_iou + torch.sigmoid(o2["iou_logit"].float()))
                    p_q10 = 0.5 * (p_q10 + torch.sigmoid(o2["q10_logit"].float()))
                    r_logit = 0.5 * (r_logit + o2["rank_logit"].float())

            idx_arange = torch.arange(len(cls_g), device=cls_g.device)
            p_same = cls_probs[idx_arange, cls_g]
            p_bg = cls_probs[:, BG_CLASS]
            fg_probs = cls_probs[:, :NUM_CLASSES].clone()
            fg_probs[idx_arange, cls_g] = -1.0
            p_wrong_max = fg_probs.max(dim=-1).values.clamp(min=0.0)

            ps_c.append(p_same.detach().cpu().numpy())
            pb_c.append(p_bg.detach().cpu().numpy())
            pw_c.append(p_wrong_max.detach().cpu().numpy())
            pi_c.append(p_iou.detach().cpu().numpy())
            pq_c.append(p_q10.detach().cpu().numpy())
            pr_c.append(r_logit.detach().cpu().numpy())

        ps_np = np.concatenate(ps_c, axis=0)
        pb_np = np.concatenate(pb_c, axis=0)
        pw_np = np.concatenate(pw_c, axis=0)
        pi_np = np.concatenate(pi_c, axis=0)
        pq_np = np.concatenate(pq_c, axis=0)
        pr_np = np.concatenate(pr_c, axis=0)

        offset = 0
        for ii, cnt in zip(batch["img_indices"], batch["counts"]):
            out_per_img[ii] = {
                "p_same": ps_np[offset : offset + cnt],
                "p_bg": pb_np[offset : offset + cnt],
                "p_wrong_max": pw_np[offset : offset + cnt],
                "p_iou": pi_np[offset : offset + cnt],
                "p_q10": pq_np[offset : offset + cnt],
                "rank_logit": pr_np[offset : offset + cnt],
            }
            offset += cnt

    return out_per_img


def _safe_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def blend_rank_predictions(
    records: list[dict],
    rank_outs: list[dict],
    alpha: float,
    mode: str = "combo",
) -> list[np.ndarray]:
    """Blend Stage-1 matched scores with pure visual ranking scores (boxes untouched)."""
    blended = []
    for rec, ro in zip(records, rank_outs):
        pr = rec["preds"].copy()
        nk = len(ro["p_q10"])
        if nk > 0 and len(pr) > 0 and alpha > 0.0:
            base_logit = _safe_logit(pr[:nk, 4])
            if mode == "q10":
                vis_logit = _safe_logit(ro["p_q10"])
            elif mode == "rank":
                vis_logit = np.clip(ro["rank_logit"], -10.0, 10.0)
            elif mode == "cls":
                vis_logit = _safe_logit(ro["p_same"])
            elif mode == "iou":
                vis_logit = _safe_logit(ro["p_iou"])
            elif mode == "combo":
                # Geometric mean of 13-class verification, COCO q10 quality, and pairwise rank prob
                p_r = 1.0 / (1.0 + np.exp(-np.clip(ro["rank_logit"], -10.0, 10.0)))
                vis_p = (
                    (np.clip(ro["p_same"], 1e-4, 1.0) ** 0.35)
                    * (np.clip(ro["p_q10"], 1e-4, 1.0) ** 0.35)
                    * (np.clip(p_r, 1e-4, 1.0) ** 0.30)
                )
                vis_logit = _safe_logit(vis_p)
            else:
                raise ValueError(f"Unknown blend mode={mode!r}")

            new_logit = (1.0 - alpha) * base_logit + alpha * vis_logit
            pr[:nk, 4] = 1.0 / (1.0 + np.exp(-np.clip(new_logit, -15.0, 15.0)))

        pr = apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100)
        blended.append(pr)
    return blended


def eval_ranker_on_records(
    records: list[dict],
    rank_outs: list[dict],
    alpha: float,
    mode: str = "combo",
) -> tuple[dict, dict, float]:
    preds = blend_rank_predictions(records, rank_outs, alpha=alpha, mode=mode)
    ev_recs = [
        {"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": p, "sub": r["sub"]}
        for r, p in zip(records, preds)
    ]
    m = compute_metrics(ev_recs)
    nt = round(float(np.mean([m["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"])), 5)
    return m, summarize(m), nt


def build_outer_calibrator_features(rec: dict, ro: dict) -> np.ndarray:
    """Build 18-d decoupled outer calibration features: 6 pure visual + 12 Stage-1 priors."""
    nk = len(ro["p_q10"])
    if nk == 0:
        return np.zeros((0, 6 + PRIOR_DIM), dtype=np.float32)
    p_same = np.clip(ro["p_same"], 1e-4, 1.0 - 1e-4)
    p_bg = np.clip(ro["p_bg"], 1e-4, 1.0 - 1e-4)
    p_wrong = np.clip(ro["p_wrong_max"], 1e-4, 1.0 - 1e-4)
    vis_feats = np.column_stack(
        [
            _safe_logit(p_same),
            _safe_logit(p_bg),
            np.log(p_same / p_wrong),
            _safe_logit(ro["p_iou"]),
            _safe_logit(ro["p_q10"]),
            np.clip(ro["rank_logit"], -10.0, 10.0),
        ]
    ).astype(np.float32)
    pri = rec["priors"][:nk].astype(np.float32)
    return np.concatenate([vis_feats, pri], axis=1)


def eval_nested_outer_calibrator(records: list[dict], rank_outs: list[dict], n_splits: int = 5, l2_reg: float = 10.0) -> dict:
    """Leak-free inner-CV evaluation of a tiny L2-regularized linear logit residual calibrator."""
    # Fit residual logit delta = X_norm @ w + b predicting y_q10 (or binary TP) strictly out-of-fold
    n_img = len(records)
    feats_per_img = [build_outer_calibrator_features(r, ro) for r, ro in zip(records, rank_outs)]
    y_per_img = [compute_pure_visual_targets(r["preds"][: len(ro["p_q10"])], r["gt"], r["gt_cls"])[2] for r, ro in zip(records, rank_outs)]

    # Deterministic image-level split into n_splits inner folds
    oof_calib_logits: list[np.ndarray] = [None] * n_img
    for s in range(n_splits):
        val_idx = [i for i in range(n_img) if i % n_splits == s]
        tr_idx = [i for i in range(n_img) if i % n_splits != s]
        X_tr = np.concatenate([feats_per_img[i] for i in tr_idx if len(feats_per_img[i]) > 0], axis=0)
        y_tr = np.concatenate([y_per_img[i] for i in tr_idx if len(y_per_img[i]) > 0], axis=0)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-3)
        Xn_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)

        # Solve regularized weighted ridge regression to target logit-smoothed y_q10 -> fast, closed-form, convex
        y_tgt = _safe_logit(np.clip(y_tr, 0.02, 0.98))
        # Upweight positive samples so 85% BG doesn't drown out IoU ranking slope
        w_sample = np.where(y_tr > 0.0, 4.0, 1.0).astype(np.float32)
        Xa = np.concatenate([Xn_tr, np.ones((len(Xn_tr), 1), dtype=np.float32)], axis=1)
        XtW = Xa.T * w_sample[None, :]
        A = XtW @ Xa + l2_reg * np.eye(Xa.shape[1], dtype=np.float32)
        A[-1, -1] -= l2_reg  # do not regularize intercept
        b_vec = XtW @ y_tgt
        theta = np.linalg.solve(A, b_vec).astype(np.float32)

        for i in val_idx:
            Xi = feats_per_img[i]
            if len(Xi) == 0:
                oof_calib_logits[i] = np.zeros((0,), dtype=np.float32)
            else:
                Xni = np.clip((Xi - mu) / sd, -6.0, 6.0)
                Xai = np.concatenate([Xni, np.ones((len(Xni), 1), dtype=np.float32)], axis=1)
                oof_calib_logits[i] = np.clip(Xai @ theta, -10.0, 10.0)

    best_res = None
    for alpha in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00):
        blended = []
        for r, clog in zip(records, oof_calib_logits):
            pr = r["preds"].copy()
            nk = len(clog)
            if nk > 0 and len(pr) > 0:
                base_l = _safe_logit(pr[:nk, 4])
                nl = (1.0 - alpha) * base_l + alpha * clog
                pr[:nk, 4] = 1.0 / (1.0 + np.exp(-np.clip(nl, -15.0, 15.0)))
            blended.append(apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100))
        m = compute_metrics([{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": p, "sub": r["sub"]} for r, p in zip(records, blended)])
        s = summarize(m)
        nt = round(float(np.mean([m["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"])), 5)
        if best_res is None or s["mAP50-95"] > best_res["mAP50-95"]:
            best_res = {"alpha": alpha, **s, "no_tri": nt}
    return best_res


def train_one_fold(
    fold: int,
    oof_props: dict[int, list[dict]],
    run_root: Path,
    backbone_name: str = "convnext_small",
    epochs: int = 10,
    img_batch: int = 3,
    grad_accum: int = 2,
    eval_img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
    lr_backbone: float = 5e-5,
    lr_head: float = 5e-4,
    top_k: int = 60,
    context_scale: float = RANKER_CONTEXT_SCALE,
    seed: int = 20261217,
) -> dict:
    seed_everything(seed + fold * 101)
    fold_dir = run_root / f"f{fold}"
    wt_dir = run_root / "weights"
    fold_dir.mkdir(parents=True, exist_ok=True)
    wt_dir.mkdir(parents=True, exist_ok=True)

    train_recs = [r for k in range(5) if k != fold for r in oof_props[k]]
    val_recs = oof_props[fold]

    # Exact baseline on val fold
    zero_val = [
        {"p_same": np.zeros((0,), np.float32), "p_bg": np.zeros((0,), np.float32), "p_wrong_max": np.zeros((0,), np.float32), "p_iou": np.zeros((0,), np.float32), "p_q10": np.zeros((0,), np.float32), "rank_logit": np.zeros((0,), np.float32)}
        for _ in val_recs
    ]
    _, s_base, nt_base = eval_ranker_on_records(val_recs, zero_val, alpha=0.0)
    print(
        f"\n=== [ScoreRanker Fold {fold}] Baseline 3-Fam OOF: {s_base} | no_tri={nt_base:.5f} "
        f"(train={len(train_recs)}, val={len(val_recs)}, top_k={top_k}, ctx={context_scale}) ===",
        flush=True,
    )

    train_ds = PureProposalRankDataset(
        train_recs,
        top_k=top_k,
        context_scale=context_scale,
        train=True,
        ir_drop_p=0.15,
        seed=seed + fold * 1009,
    )
    loader_kw = {
        "batch_size": img_batch,
        "shuffle": True,
        "num_workers": workers,
        "collate_fn": collate_rank_images,
        "pin_memory": True,
        "drop_last": False,
    }
    if workers > 0:
        loader_kw["worker_init_fn"] = _worker_init_fn
        loader_kw["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, **loader_kw)

    model = ScoreRankRefiner(backbone_name=backbone_name, pretrained=True, num_classes=NUM_CLASSES).cuda()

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

    def _save_ckpt(path: Path, ep: int, val_map: float) -> None:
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
                "context_scale": context_scale,
                "val_map_monitor": float(val_map),
                "model_state_dict": bf16_sd,
            },
            tmp,
        )
        os.replace(tmp, path)

    best_val_map = -1.0
    best_ep = 0
    history = []
    opt_step = 0

    for ep in range(1, epochs + 1):
        t0 = monotonic()
        train_ds.set_epoch(ep)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        sum_tot = sum_cls = sum_q10 = sum_iou = sum_pair = 0.0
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
                "cls_ids": cls_g,
                "y_cls": batch["y_cls"].cuda(non_blocking=True),
                "y_iou": batch["y_iou"].cuda(non_blocking=True),
                "y_q10": batch["y_q10"].cuda(non_blocking=True),
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(crops_g, geoms_g, cls_g)
                loss, st = compute_ranker_loss(out, batch_g)

            (loss / float(grad_accum)).backward()
            accum_cnt += 1
            sum_tot += st["tot"]
            sum_cls += st["cls"]
            sum_q10 += st["q10"]
            sum_iou += st["iou"]
            sum_pair += st["pair"]
            n_batches += 1

            is_last = (step_i + 1) == len(train_loader)
            if accum_cnt >= grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1
                accum_cnt = 0

        # Per-epoch clean validation monitor (combo mode, alpha=0.20, fast single-view)
        val_outs_fast = predict_rank_records(
            model,
            val_recs,
            top_k=top_k,
            context_scale=context_scale,
            img_batch=eval_img_batch,
            max_crop_batch=max_crop_batch,
            workers=workers,
            use_hflip_tta=False,
        )
        _, sv_20, nt_20 = eval_ranker_on_records(val_recs, val_outs_fast, alpha=0.20, mode="combo")
        _, sv_35, nt_35 = eval_ranker_on_records(val_recs, val_outs_fast, alpha=0.35, mode="combo")
        _, sv_iou18, nt_iou18 = eval_ranker_on_records(val_recs, val_outs_fast, alpha=0.18, mode="iou")
        all_gt_iou = np.concatenate([r["max_iou"][: len(ro["p_iou"])] for r, ro in zip(val_recs, val_outs_fast) if len(ro["p_iou"])])
        all_p_iou = np.concatenate([ro["p_iou"] for ro in val_outs_fast if len(ro["p_iou"])])
        corr_iou = float(np.corrcoef(all_gt_iou, all_p_iou)[0, 1]) if len(all_gt_iou) > 1 else 0.0
        dt = monotonic() - t0
        nb = max(1, n_batches)

        rec_ep = {
            "epoch": ep,
            "loss_tot": round(sum_tot / nb, 4),
            "loss_cls": round(sum_cls / nb, 4),
            "loss_q10": round(sum_q10 / nb, 4),
            "loss_iou": round(sum_iou / nb, 4),
            "loss_pair": round(sum_pair / nb, 4),
            "val_a20": sv_20,
            "val_nt20": nt_20,
            "val_a35": sv_35,
            "val_nt35": nt_35,
            "val_iou18": sv_iou18,
            "val_nt_iou18": nt_iou18,
            "corr_all_iou": round(corr_iou, 4),
            "sec": round(dt, 1),
        }
        history.append(rec_ep)

        tag = ""
        if sv_20["mAP50-95"] > best_val_map:
            best_val_map = sv_20["mAP50-95"]
            best_ep = ep
            _save_ckpt(wt_dir / f"f{fold}_best.pt", ep, best_val_map)
            tag = " *BEST*"
        _save_ckpt(wt_dir / f"f{fold}_last.pt", ep, sv_20["mAP50-95"])

        print(
            f"  [Rank F{fold}] Ep {ep:02d}/{epochs} | loss={rec_ep['loss_tot']:.4f} "
            f"(cls={rec_ep['loss_cls']:.3f} q10={rec_ep['loss_q10']:.3f} iou={rec_ep['loss_iou']:.3f} pair={rec_ep['loss_pair']:.3f}) | "
            f"iou.18:{sv_iou18['mAP50-95']:.5f}(d9={sv_iou18['dense9']:.5f} nt={nt_iou18:.5f} r={corr_iou:.4f}) | "
            f"cmb.20:{sv_20['mAP50-95']:.5f}(nt={nt_20:.5f}) | {dt:.1f}s{tag}",
            flush=True,
        )

    (fold_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    # Full HFlip-TTA validation evaluation on both unbiased last.pt and best.pt
    ck_last = _load_ckpt_weights_fp32(wt_dir / f"f{fold}_last.pt")
    model.load_state_dict(ck_last["model_state_dict"], strict=True)
    last_outs = predict_rank_records(
        model, val_recs, top_k=top_k, context_scale=context_scale, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True
    )
    noir_outs = predict_rank_records(
        model, val_recs, top_k=top_k, context_scale=context_scale, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True, zero_ir=True
    )

    ck_best = _load_ckpt_weights_fp32(wt_dir / f"f{fold}_best.pt")
    model.load_state_dict(ck_best["model_state_dict"], strict=True)
    best_outs = predict_rank_records(
        model, val_recs, top_k=top_k, context_scale=context_scale, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True
    )

    with open(fold_dir / "val_rank_preds_last.pkl", "wb") as f:
        pickle.dump({"fold": fold, "ckpt": "last", "epoch": ck_last["epoch"], "stems": [r["stem"] for r in val_recs], "outs": last_outs}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(fold_dir / "val_rank_preds_best.pkl", "wb") as f:
        pickle.dump({"fold": fold, "ckpt": "best", "epoch": ck_best["epoch"], "stems": [r["stem"] for r in val_recs], "outs": best_outs}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Disentangled head ablation on unbiased last.pt
    alpha_grid = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00)
    mode_results = {}
    for mode in ("cls", "iou", "q10", "rank", "combo"):
        best_m = None
        for a in alpha_grid:
            m_a, s_a, nt_a = eval_ranker_on_records(val_recs, last_outs, alpha=a, mode=mode)
            if best_m is None or s_a["mAP50-95"] > best_m[1]["mAP50-95"]:
                best_m = (a, s_a, nt_a, m_a)
        a_b, s_b, nt_b, m_b = best_m
        mode_results[mode] = {
            "alpha": a_b,
            **s_b,
            "no_tri": nt_b,
            "gain": round(s_b["mAP50-95"] - s_base["mAP50-95"], 5),
            "mAP50_gain": round(s_b["mAP50"] - s_base["mAP50"], 4),
            "mAP75_gain": round(s_b["mAP75"] - s_base["mAP75"], 4),
            "no_tri_gain": round(nt_b - nt_base, 5),
        }
        if mode == "combo":
            combo_per_class = {c: round(m_b["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"], 4) for c in CLASS_NAMES}

    a_combo = mode_results["combo"]["alpha"]
    _, s_noir, nt_noir = eval_ranker_on_records(val_recs, noir_outs, alpha=a_combo, mode="combo")
    _, s_best_ck, nt_best_ck = eval_ranker_on_records(val_recs, best_outs, alpha=a_combo, mode="combo")
    outer_cal_last = eval_nested_outer_calibrator(val_recs, last_outs)

    report = {
        "fold": fold,
        "backbone": backbone_name,
        "top_k": top_k,
        "context_scale": context_scale,
        "best_epoch": int(ck_best["epoch"]),
        "last_epoch": int(ck_last["epoch"]),
        "base": {**s_base, "no_tri": nt_base},
        "modes_last": mode_results,
        "best_ckpt_at_combo_alpha": {**s_best_ck, "no_tri": nt_best_ck, "gain": round(s_best_ck["mAP50-95"] - s_base["mAP50-95"], 5)},
        "zero_ir_at_combo_alpha": {
            **s_noir,
            "no_tri": nt_noir,
            "ir_gain": round(mode_results["combo"]["mAP50-95"] - s_noir["mAP50-95"], 5),
        },
        "outer_calibrator_inner_cv_last": {
            **outer_cal_last,
            "gain": round(outer_cal_last["mAP50-95"] - s_base["mAP50-95"], 5),
            "mAP75_gain": round(outer_cal_last["mAP75"] - s_base["mAP75"], 4),
        },
        "per_class_combo": combo_per_class,
    }
    (fold_dir / "ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [ScoreRanker Fold {fold} Ablation Summary] ===\n{json.dumps(report, indent=2)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return report


def run_dry_run(run_root: Path, backbone_name: str = "convnext_small", top_k: int = 60, img_batch: int = 3) -> None:
    """Mandatory Stage-0 end-to-end verification: target invariants, Mask-Dual-Pooling, Pairwise loss edge cases, GPU peak VRAM, TTA, zip."""
    print(f"=== [DRY-RUN ScoreRankRefiner backbone={backbone_name} top_k={top_k} img_batch={img_batch}] ===", flush=True)
    t0 = monotonic()

    # 1. Verify contradiction-free visual target invariants (same-cls TP, wrong-cls confusion, BG, duplicate consistency)
    gt = np.array([[100.0, 100.0, 200.0, 200.0], [300.0, 100.0, 400.0, 200.0]], dtype=np.float32)
    gt_cls = np.array([0, 6], dtype=np.int64)
    preds = np.array(
        [
            [102.0, 102.0, 198.0, 198.0, 0.90, 0],  # high-IoU same-class TP
            [105.0, 105.0, 195.0, 195.0, 0.60, 0],  # duplicate same-class TP -> MUST stay positive, zero contradiction!
            [302.0, 102.0, 398.0, 198.0, 0.70, 4],  # wrong class (4 instead of 6) -> y_cls=6, y_iou=0, y_q10=0
            [500.0, 500.0, 550.0, 550.0, 0.50, 0],  # pure background -> y_cls=BG(12), y_iou=0, y_q10=0
        ],
        dtype=np.float32,
    )
    yc, yi, yq = compute_pure_visual_targets(preds, gt, gt_cls)
    assert yc.tolist() == [0, 0, 6, BG_CLASS], f"Unexpected y_cls={yc}"
    assert yi[0] > 0.90 and yi[1] > 0.80 and yi[2] == 0.0 and yi[3] == 0.0, f"Unexpected y_iou={yi}"
    assert yq[0] > yq[1] > 0.5 and yq[2] == 0.0 and yq[3] == 0.0, f"Unexpected y_q10={yq}"

    # 2. Model build, zero-init aux stem, GPU bf16 train peak (img_batch * top_k crops), edge cases (zero valid pairs!)
    model = ScoreRankRefiner(backbone_name=backbone_name, pretrained=True, num_classes=NUM_CLASSES).cuda()
    assert float(model.features[0][0].aux_conv.weight.detach().abs().max()) == 0.0, "aux_conv not zero-init!"

    for edge_name, bs, zero_pairs in (("normal_peak", img_batch * top_k, False), ("zero_pairs_edge", 16, True)):
        torch.cuda.reset_peak_memory_stats()
        crops_t = torch.randn(bs, 7, CROP_SIZE, CROP_SIZE, device="cuda")
        crops_t[:, 6] = 0.0
        crops_t[:, 6, 40:184, 60:164] = 1.0  # realistic proposal mask
        geoms_t = torch.randn(bs, GEOM_DIM, device="cuda")
        cls_t = torch.zeros(bs, dtype=torch.long, device="cuda") if zero_pairs else torch.randint(0, NUM_CLASSES, (bs,), device="cuda")
        yq_t = torch.zeros(bs, device="cuda") if zero_pairs else (torch.randint(0, 11, (bs,), device="cuda").float() / 10.0)
        batch_g = {
            "cls_ids": cls_t,
            "y_cls": torch.full((bs,), BG_CLASS, dtype=torch.long, device="cuda") if zero_pairs else torch.randint(0, NUM_CLASSES + 1, (bs,), device="cuda"),
            "y_iou": yq_t,
            "y_q10": yq_t,
        }
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(crops_t, geoms_t, cls_t)
            loss, st = compute_ranker_loss(out, batch_g)
        assert torch.isfinite(loss), f"Non-finite loss in {edge_name}: {st}"
        loss.backward()
        if edge_name == "normal_peak":
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            g_rgb = float(model.features[0][0].rgb_conv.weight.grad.abs().sum())
            g_ir = float(model.features[0][0].aux_conv.weight.grad[:, :3].abs().sum())
            g_msk = float(model.features[0][0].aux_conv.weight.grad[:, 3:4].abs().sum())
            g_cls = float(model.cls_head[-1].weight.grad.abs().sum())
            g_q = float(model.qual_head[-1].weight.grad.abs().sum())
            assert g_rgb > 0 and g_ir > 0 and g_msk > 0 and g_cls > 0 and g_q > 0
            print(
                f"  [DRY-RUN PEAK OK] bs={bs} | peak_VRAM={vram_gb:.2f} GB | loss={st} | "
                f"grads(rgb={g_rgb:.2e}, ir={g_ir:.2e}, mask={g_msk:.2e}, cls={g_cls:.2e}, qual={g_q:.2e})",
                flush=True,
            )

    # 3. Checkpoint bf16 save -> weights_only=True reload round-trip
    run_root.mkdir(parents=True, exist_ok=True)
    tmp_ck = run_root / "_dry_run_ranker.pt"
    bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    torch.save({"epoch": 1, "backbone": backbone_name, "top_k": top_k, "model_state_dict": bf16_sd}, tmp_ck)
    reloaded = _load_ckpt_weights_fp32(tmp_ck)
    model.load_state_dict(reloaded["model_state_dict"], strict=True)
    tmp_ck.unlink(missing_ok=True)

    # 4. End-to-end real image read + empty image edge case + HFlip TTA + blend + zip export
    vis_dir = ROOT / "data/Train2000/visible"
    sample_imgs = (sorted(vis_dir.glob("*.png")) + sorted(vis_dir.glob("*.jpg")))[:2]
    assert len(sample_imgs) >= 2
    fake_recs = []
    for si, p in enumerate(sample_imgs):
        rgb0, _ = read_rgb_ir_arrays(p)
        h, w = rgb0.shape[:2]
        if si == 0:
            pr = np.array([[50.3, 50.7, 150.9, 180.2, 0.6, 0], [200.4, 200.1, 240.8, 240.6, 0.3, 6]], dtype=np.float32)
            gt_a = np.array([[54.0, 52.0, 148.0, 178.0], [202.0, 198.0, 242.0, 241.0]], dtype=np.float32)
            gt_c = np.array([0, 6], dtype=np.int64)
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
                "priors": np.zeros((len(pr), PRIOR_DIM), dtype=np.float32),
                "gt": gt_a,
                "gt_cls": gt_c,
                "tiny": np.zeros((len(gt_a),), dtype=bool),
                "sub": "png" if p.suffix.lower() == ".png" else "jpg",
            }
        )

    outs = predict_rank_records(model, fake_recs, top_k=top_k, img_batch=2, max_crop_batch=1, workers=2, use_hflip_tta=True)
    blended = blend_rank_predictions(fake_recs, outs, alpha=0.25, mode="combo")
    dry_zip_dir = run_root / "_dry_run_zip"
    zrep = write_submission_zip(fake_recs, blended, dry_zip_dir, expected_count=len(fake_recs))
    (dry_zip_dir / "results.zip").unlink(missing_ok=True)
    dry_zip_dir.rmdir()
    print(f"  [DRY-RUN CKPT + TTA(chunk=1,w=2) + ZIP OK] imgs={len(fake_recs)} | empty={zrep['empty_files']} | boxes={zrep['boxes']}", flush=True)
    print(f"=== [DRY-RUN PASSED] in {monotonic()-t0:.1f}s ===", flush=True)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dry_run", "train"), required=True)
    ap.add_argument("--run-root", type=Path, default=ROOT / "runs/1217_score_ranker_cxs")
    ap.add_argument("--proposals-oof", type=Path, default=ROOT / "runs/1217_roi_refiner_cxs/proposals_oof_3fam.pkl")
    ap.add_argument("--backbone", choices=("convnext_small", "convnext_base", "convnext_large"), default="convnext_small")
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--img-batch", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-img-batch", type=int, default=4)
    ap.add_argument("--max-crop-batch", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--context-scale", type=float, default=RANKER_CONTEXT_SCALE)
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
            context_scale=args.context_scale,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
