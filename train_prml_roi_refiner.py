"""Native-Resolution (1920x1080) Dual-Modality RGB+IR Cascade ROI Visual Refiner.

Second-stage visual refiner operating directly on uncompressed native RGB+IR crops around
first-stage 3-family WBF proposals (plus explicit 7th-channel proposal mask):
  - Attacks the measured +0.138 box-tightening ceiling (21.2% of detected targets stuck in
    0.50 <= IoU < 0.75) and +0.094 confidence-ranking ceiling in Top-60 candidates.
  - Uses standard OOF stacking (prior z-score stats fit strictly on training folds only;
    epoch selection tracks both val-fold best.pt and unbiased last.pt for overfitting audit).
  - BoxRefinerHead uses spatial 4x4 ConvNeXt feature map + crop geometry + class embedding
    (zero first-stage prior shortcut), trained on real positive proposals + jittered GT crops.
  - FusedQualityHead combines visual features + geometry + class embedding + z-scored 12-dim
    first-stage cluster prior (with prior dropout), trained ONLY on real OOF proposals.
  - Uses score_mode='matched' intra-family 5-fold collapse for Test1000 to preserve 1:1 OOF
    score/prior distribution parity, verified by an explicit 12-dim OOF-vs-Test distribution gate.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models

import yaml

# Set OpenCV single-threaded at module import so Windows spawn / Linux fork workers never oversubscribe.
cv2.setNumThreads(1)

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import (
    DENSE9,
    LEGACY_DEFAULT_LOCAL_GEOM,
    RARE3,
    local_cfg_geometry,
    sha256_file,
    summarize,
    wbf_weighted,
)
from dataset_tools.train_eval_meta_stacker import (
    cluster_image_with_features,
    compute_coco_quality_targets,
    make_family_local_views,
)
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_TEST_DIR,
    _overlap,
    apply_export_postproc,
    compute_metrics,
    seed_everything,
)

DEFAULT_OOF_CACHES = [
    "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl",
    "runs/1213_obj365_rgbir_oof/oof_cache_swa_k200.pkl",
    "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl",
]
DEFAULT_TEST_CACHES = [
    "runs/1211_rgbir_cv5_oof/test1000_views_swa_k200.pkl",
    "runs/1213_obj365_rgbir_oof/test1000_views_swa_k200.pkl",
    "runs/1214_deimv2_rgbir_oof/test1000_views_swa_k200.pkl",
]
DEFAULT_FAMILY_WEIGHTS = [1.0, 1.0, 1.25]

# Exact 12-dim structural prior slice from cluster_image_with_features (30-dim):
PRIOR_NAMES = [
    "base_logit",
    "base_score",
    "max_sc",
    "std_sc",
    "fam_ratio",
    "mean_m_iou",
    "max_other_iou",
    "max_other_sc_hi",
    "log_bw_n",
    "log_bh_n",
    "border_d",
    "is_jpg",
]
PRIOR_COLS = [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 15, 16]
PRIOR_DIM = len(PRIOR_COLS)
GEOM_DIM = 4
PROPOSAL_BUILDER_VER = 3

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

BOX_DELTA_CLAMP = 0.50
CROP_SIZE = 224
CONTEXT_SCALE = 1.8
MIN_CROP_SIDE = 48.0


def _worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(1)


def read_rgb_ir_arrays(visible_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load spatially aligned native RGB (H,W,3 uint8) and IR (H,W,3 uint8), skipping unused depth."""
    parts = list(visible_path.parts)
    if "visible" not in parts[:-1]:
        raise ValueError(f"Expected image inside a 'visible' directory: {visible_path}")
    idx = max(i for i, part in enumerate(parts[:-1]) if part == "visible")
    ir_parts = parts.copy()
    ir_parts[idx] = "infrared"
    ir_path = Path(*ir_parts)
    if not ir_path.is_file():
        raise FileNotFoundError(f"Missing infrared image: {ir_path}")

    vis_bgr = cv2.imread(str(visible_path), cv2.IMREAD_COLOR)
    ir_bgr = cv2.imread(str(ir_path), cv2.IMREAD_COLOR)
    if vis_bgr is None or ir_bgr is None:
        raise ValueError(f"Failed to decode RGB/IR pair for {visible_path}")

    rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    ir = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if ir.shape[:2] != (h, w):
        ir = cv2.resize(ir, (w, h), interpolation=cv2.INTER_LINEAR)
    return rgb, ir


def crop_square_bounds(
    box_xyxy: np.ndarray,
    hw: tuple[int, int],
    context_scale: float = CONTEXT_SCALE,
    min_side: float = MIN_CROP_SIDE,
) -> tuple[float, float, float, float, int, int, int]:
    """Single source of truth for clamped box coordinates and integer square crop window (ix0, iy0, s_int)."""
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

    side = max(context_scale * max(bw, bh), min_side)
    s_int = max(1, int(math.ceil(side)))
    ix0 = int(math.floor(cx - 0.5 * s_int))
    iy0 = int(math.floor(cy - 0.5 * s_int))
    return x1, y1, x2, y2, ix0, iy0, s_int


def extract_7ch_roi_crop(
    rgb: np.ndarray,
    ir: np.ndarray,
    box_xyxy: np.ndarray,
    crop_size: int = CROP_SIZE,
    context_scale: float = CONTEXT_SCALE,
    min_side: float = MIN_CROP_SIDE,
    zero_ir: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract aspect-ratio-preserving square native crop + 7th-channel exact proposal mask.

    Returns:
      - crop: float32 array of shape (7, crop_size, crop_size)
      - geom: float32 array of shape (4,): [bw/s_int, bh/s_int, log(bw/bh), context_scale*max(bw,bh)/s_int]
      - mirror_axis_x: exact physical horizontal-flip axis (ix0 + 0.5 * s_int) of the crop
    """
    h, w = rgb.shape[:2]
    x1, y1, x2, y2, ix0, iy0, s_int = crop_square_bounds(box_xyxy, (h, w), context_scale=context_scale, min_side=min_side)
    ix1 = ix0 + s_int
    iy1 = iy0 + s_int

    sx0, sy0 = max(0, ix0), max(0, iy0)
    sx1, sy1 = min(w, ix1), min(h, iy1)
    dx0, dy0 = sx0 - ix0, sy0 - iy0
    dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)

    # Neutral mid-gray (128) padding for RGB out-of-bounds; zero padding for IR (matches sensor border)
    patch_rgb = np.full((s_int, s_int, 3), 128, dtype=np.uint8)
    patch_ir = np.zeros((s_int, s_int, 3), dtype=np.uint8)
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

    scale = float(crop_size) / float(s_int)
    mx1 = int(np.clip(round((x1 - ix0) * scale), 0, crop_size - 1))
    my1 = int(np.clip(round((y1 - iy0) * scale), 0, crop_size - 1))
    mx2 = int(np.clip(round((x2 - ix0) * scale), mx1 + 1, crop_size))
    my2 = int(np.clip(round((y2 - iy0) * scale), my1 + 1, crop_size))

    mask = np.zeros((1, crop_size, crop_size), dtype=np.float32)
    mask[0, my1:my2, mx1:mx2] = 1.0

    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    geom = np.array(
        [
            bw / float(s_int),
            bh / float(s_int),
            math.log(bw / bh),
            (context_scale * max(bw, bh)) / float(s_int),
        ],
        dtype=np.float32,
    )
    mirror_axis_x = float(ix0) + 0.5 * float(s_int)
    box_clamped = np.array([x1, y1, x2, y2], dtype=np.float32)
    return np.concatenate([rgb_f, ir_f, mask], axis=0), geom, mirror_axis_x, box_clamped


def mirror_box_x(box_xyxy: np.ndarray, axis_x: float) -> np.ndarray:
    """Mirror a single box (x1, y1, x2, y2) across vertical line x = axis_x."""
    a2 = 2.0 * float(axis_x)
    return np.array([a2 - float(box_xyxy[2]), float(box_xyxy[1]), a2 - float(box_xyxy[0]), float(box_xyxy[3])], dtype=np.float32)


def compute_box_delta(prop_xyxy: np.ndarray, gt_xyxy: np.ndarray) -> np.ndarray:
    """Normalized edge offsets (dx1, dy1, dx2, dy2) relative to proposal (bw, bh)."""
    x1, y1, x2, y2 = [float(v) for v in prop_xyxy]
    gx1, gy1, gx2, gy2 = [float(v) for v in gt_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    return np.array(
        [(gx1 - x1) / bw, (gy1 - y1) / bh, (gx2 - x2) / bw, (gy2 - y2) / bh],
        dtype=np.float32,
    )


def apply_box_delta_np(
    boxes_xyxy: np.ndarray,
    deltas: np.ndarray,
    hw: tuple[int, int],
    beta: float = 1.0,
    preserve_min_max_side: float = 12.0,
) -> np.ndarray:
    """Apply clamped residual box refinement safely (never inverts or shrinks valid boxes below min_side)."""
    if len(boxes_xyxy) == 0 or beta <= 0.0:
        return boxes_xyxy.copy()
    h, w = float(hw[0]), float(hw[1])
    out = boxes_xyxy.copy().astype(np.float32)
    bw = np.maximum(1.0, out[:, 2] - out[:, 0])
    bh = np.maximum(1.0, out[:, 3] - out[:, 1])
    orig_max_side = np.maximum(bw, bh)

    nx1 = np.clip(out[:, 0] + beta * deltas[:, 0] * bw, 0.0, w)
    ny1 = np.clip(out[:, 1] + beta * deltas[:, 1] * bh, 0.0, h)
    nx2 = np.clip(out[:, 2] + beta * deltas[:, 2] * bw, 0.0, w)
    ny2 = np.clip(out[:, 3] + beta * deltas[:, 3] * bh, 0.0, h)
    new_bw = nx2 - nx1
    new_bh = ny2 - ny1
    new_max_side = np.maximum(new_bw, new_bh)

    # Guard against box inversion AND never allow refinement to delete a valid small object below min_side
    valid = (new_bw >= 2.0) & (new_bh >= 2.0) & ((orig_max_side < preserve_min_max_side) | (new_max_side >= preserve_min_max_side))
    out[valid, 0] = nx1[valid]
    out[valid, 1] = ny1[valid]
    out[valid, 2] = nx2[valid]
    out[valid, 3] = ny2[valid]
    return out


def flip_delta_x(delta: np.ndarray) -> np.ndarray:
    """Exact horizontal-flip symmetry transform for (dx1, dy1, dx2, dy2)."""
    out = delta.copy()
    if out.ndim == 1:
        out[0], out[2] = -delta[2], -delta[0]
    else:
        out[:, 0], out[:, 2] = -delta[:, 2], -delta[:, 0]
    return out


def pairwise_giou_loss(pred_xyxy: torch.Tensor, gt_xyxy: torch.Tensor) -> torch.Tensor:
    """Exact elementwise Generalized IoU loss (1 - GIoU) in fp32 for aligned box pairs (N, 4)."""
    pred_f = pred_xyxy.float()
    gt_f = gt_xyxy.float()
    px1, py1, px2, py2 = pred_f.unbind(dim=-1)
    gx1, gy1, gx2, gy2 = gt_f.unbind(dim=-1)
    px2 = torch.maximum(px2, px1 + 1e-3)
    py2 = torch.maximum(py2, py1 + 1e-3)
    gx2 = torch.maximum(gx2, gx1 + 1e-3)
    gy2 = torch.maximum(gy2, gy1 + 1e-3)

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    area_p = (px2 - px1) * (py2 - py1)
    area_g = (gx2 - gx1) * (gy2 - gy1)
    union = (area_p + area_g - inter).clamp(min=1e-6)
    iou = inter / union

    cx1 = torch.minimum(px1, gx1)
    cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2)
    cy2 = torch.maximum(py2, gy2)
    c_area = ((cx2 - cx1).clamp(min=1e-3)) * ((cy2 - cy1).clamp(min=1e-3))
    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).clamp(min=0.0, max=2.0)


def jitter_gt_box(gt_xyxy: np.ndarray, hw: tuple[int, int], rng: random.Random, tight: bool = False) -> np.ndarray | None:
    """Generate a realistic perturbed box around GT (loose IoU in [0.42, 0.92] or tight identity IoU in [0.90, 1.00])."""
    h, w = float(hw[0]), float(hw[1])
    x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6.0 or bh < 6.0:
        return None
    if tight:
        for _ in range(4):
            j1 = rng.uniform(-0.035, 0.035)
            j2 = rng.uniform(-0.035, 0.035)
            j3 = rng.uniform(-0.035, 0.035)
            j4 = rng.uniform(-0.035, 0.035)
            nx1 = max(0.0, min(x1 + j1 * bw, w - 4.0))
            ny1 = max(0.0, min(y1 + j2 * bh, h - 4.0))
            nx2 = max(nx1 + 4.0, min(x2 + j3 * bw, w))
            ny2 = max(ny1 + 4.0, min(y2 + j4 * bh, h))
            cand = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
            iou = float(_overlap(cand[None, :], gt_xyxy[None, :])[0, 0])
            if iou >= 0.90:
                return cand
        return gt_xyxy.astype(np.float32).copy()
    for _ in range(6):
        j1 = rng.uniform(-0.24, 0.24)
        j2 = rng.uniform(-0.24, 0.24)
        j3 = rng.uniform(-0.24, 0.24)
        j4 = rng.uniform(-0.24, 0.24)
        nx1 = max(0.0, min(x1 + j1 * bw, w - 4.0))
        ny1 = max(0.0, min(y1 + j2 * bh, h - 4.0))
        nx2 = max(nx1 + 4.0, min(x2 + j3 * bw, w))
        ny2 = max(ny1 + 4.0, min(y2 + j4 * bh, h))
        cand = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
        iou = float(_overlap(cand[None, :], gt_xyxy[None, :])[0, 0])
        if 0.42 <= iou <= 0.92 and float(np.abs(compute_box_delta(cand, gt_xyxy)).max()) <= BOX_DELTA_CLAMP:
            return cand
    return None


def compute_best_same_class_gt(preds: np.ndarray, gt: np.ndarray, gt_cls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_iou, matched_gt_xyxy) for each proposal against same-class GT boxes."""
    n = len(preds)
    best_iou = np.zeros(n, dtype=np.float32)
    best_gt = np.zeros((n, 4), dtype=np.float32)
    if n == 0 or len(gt) == 0:
        return best_iou, best_gt
    ious = _overlap(preds[:, :4], gt)
    for pi in range(n):
        ci = int(preds[pi, 5])
        mask = gt_cls.astype(int) == ci
        if np.any(mask):
            idxs = np.where(mask)[0]
            bi = idxs[int(np.argmax(ious[pi, idxs]))]
            best_iou[pi] = float(ious[pi, bi])
            best_gt[pi] = gt[bi]
    return best_iou, best_gt


def resolve_vis_path(rec: dict) -> Path:
    """Resolve portable relative vis_relpath against ROOT (fallback to legacy vis_path if needed)."""
    if "vis_relpath" in rec:
        return ROOT / Path(rec["vis_relpath"])
    return Path(rec["vis_path"])


def build_proposals_cache(
    out_dir: Path,
    oof_caches: list[str],
    test_caches: list[str],
    family_weights: list[float],
    use_hflip: bool = True,
    hflip_ratio: float = 0.85,
    wbf_iou: float = 0.65,
    collapse_score_mode: str = "matched",
    max_det_keep: int = 120,
    top_k_dist: int = 60,
    need_test: bool = True,
    strict_dist: bool = False,
) -> tuple[Path, Path | None]:
    """Build verified OOF (& optional Test1000) 3-family proposal caches with separate OOF & Test fingerprints."""
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_out = out_dir / "proposals_oof_3fam.pkl"
    test_out = out_dir / "proposals_test1000_3fam.pkl"
    meta_out = out_dir / "proposals_3fam.meta.json"

    local_cfg_raw = (ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8")
    local_cfg = json.loads(local_cfg_raw)
    local_cfg_sha = hashlib.sha256(local_cfg_raw.encode("utf-8")).hexdigest()
    local_geom = local_cfg_geometry(local_cfg)

    n_fams = len(oof_caches)
    assert len(family_weights) == n_fams
    if need_test:
        assert len(test_caches) == n_fams

    oof_cache_shas = {cp: sha256_file(ROOT / cp) for cp in oof_caches}
    test_cache_shas = {cp: sha256_file(ROOT / cp) for cp in test_caches} if need_test else {}

    shared_fp = {
        "schema": PROPOSAL_BUILDER_VER,
        "family_weights": [float(w) for w in family_weights],
        "use_hflip": bool(use_hflip),
        "hflip_ratio": float(hflip_ratio),
        "wbf_iou": float(wbf_iou),
        "collapse_score_mode": collapse_score_mode,
        "prior_cols": PRIOR_COLS,
        "local_cfg_sha256": local_cfg_sha,
        "local_geom": local_geom,
        "max_det_keep": int(max_det_keep),
    }
    oof_fp = {**shared_fp, "oof_caches": oof_caches, "oof_cache_shas": oof_cache_shas}
    test_fp = {**shared_fp, "test_caches": test_caches, "test_cache_shas": test_cache_shas, "top_k_dist": int(top_k_dist)} if need_test else None

    old_meta = json.loads(meta_out.read_text(encoding="utf-8")) if meta_out.is_file() else {}
    oof_valid = oof_out.is_file() and old_meta.get("oof_fp") == oof_fp
    test_valid = (not need_test) or (test_out.is_file() and oof_valid and old_meta.get("test_fp") == test_fp)
    if oof_valid and test_valid:
        print(f"[SKIP] Verified proposal caches already exist in {out_dir}", flush=True)
        return oof_out, (test_out if need_test else None)

    t0 = monotonic()
    # 1. Build or load OOF proposals
    if not oof_valid:
        oof_fams = []
        for cp in oof_caches:
            p_abs = ROOT / cp
            mp = p_abs.with_suffix(".meta.json")
            if mp.is_file():
                m = json.loads(mp.read_text(encoding="utf-8"))
                assert m.get("local_geom") == local_geom and m.get("img_hw") == [704, 1280], f"OOF cache mismatch: {mp}"
            elif local_geom != LEGACY_DEFAULT_LOCAL_GEOM:
                raise ValueError(f"Legacy OOF cache {p_abs} incompatible with local_geom={local_geom}")
            with open(p_abs, "rb") as f:
                oof_fams.append(pickle.load(f))

        # Verify 5-fold mutual exclusion, exact 2,000-image coverage, and split alignment
        split_dir = ROOT / "data/splits/kfold5_stratified_s20261210"
        all_stems = []
        for k in range(5):
            stems0 = [r["stem"] for r in oof_fams[0][k]]
            for fi in range(1, n_fams):
                assert [r["stem"] for r in oof_fams[fi][k]] == stems0, f"OOF stem mismatch fold={k} fam={fi}"
            val_txt = split_dir / f"fold_{k}/val.txt"
            assert val_txt.is_file(), f"Missing canonical split file for validation: {val_txt}"
            split_stems = [Path(ln.strip().replace("\\", "/")).stem for ln in val_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert set(stems0) == set(split_stems), f"OOF fold {k} stems do not match {val_txt}"
            all_stems.extend(stems0)
        assert len(all_stems) == 2000 and len(set(all_stems)) == 2000, f"OOF fold overlap/count error: {len(all_stems)}/{len(set(all_stems))}"

        oof_props: dict[int, list[dict]] = {k: [] for k in range(5)}
        train_vis_rel = Path("data/Train2000/visible")
        for k in range(5):
            loc_per_fam = [make_family_local_views(fam[k], local_cfg, drop_local_cls=(8, 10)) for fam in oof_fams]
            for idx, base_rec in enumerate(oof_fams[0][k]):
                views, v_fids, v_hf, v_ws = [], [], [], []
                for fi in range(n_fams):
                    wf = float(family_weights[fi])
                    views.append(loc_per_fam[fi][idx])
                    v_fids.append(fi)
                    v_hf.append(False)
                    v_ws.append(wf)
                    if use_hflip:
                        views.append(oof_fams[fi][k][idx]["hflip_g"][:200])
                        v_fids.append(fi)
                        v_hf.append(True)
                        v_ws.append(wf * hflip_ratio)
                preds, feats = cluster_image_with_features(
                    views, v_fids, v_hf, v_ws, n_fams, base_rec["hw"], base_rec["ext"] == ".jpg", iou_thr=wbf_iou, max_det=max_det_keep
                )
                priors = feats[:, PRIOR_COLS].astype(np.float32) if len(feats) else np.zeros((0, PRIOR_DIM), dtype=np.float32)
                y_coco_q = compute_coco_quality_targets(preds, base_rec["gt"], base_rec["gt_cls"])
                max_iou, best_gt = compute_best_same_class_gt(preds, base_rec["gt"], base_rec["gt_cls"])
                rel_p = (train_vis_rel / f"{base_rec['stem']}{base_rec['ext']}").as_posix()
                assert (ROOT / rel_p).is_file(), f"Missing Train2000 image: {ROOT / rel_p}"
                oof_props[k].append(
                    {
                        "stem": base_rec["stem"],
                        "ext": base_rec["ext"],
                        "sub": base_rec["sub"],
                        "hw": base_rec["hw"],
                        "vis_relpath": rel_p,
                        "preds": preds.astype(np.float32),
                        "priors": priors,
                        "y_coco_q": y_coco_q.astype(np.float32),
                        "max_iou": max_iou.astype(np.float32),
                        "best_gt": best_gt.astype(np.float32),
                        "gt": base_rec["gt"].astype(np.float32),
                        "gt_cls": base_rec["gt_cls"].astype(np.int64),
                        "tiny": base_rec["tiny"],
                    }
                )
            print(f"  Built OOF proposals fold {k}: {len(oof_props[k])} imgs ({monotonic()-t0:.1f}s)", flush=True)
        tmp = oof_out.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(oof_props, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(oof_out)
    else:
        with open(oof_out, "rb") as f:
            oof_props = pickle.load(f)

    meta_save = {"oof_fp": oof_fp}
    # Only preserve prior test_fp metadata if old test_fp shares the exact same shared_fp (never carry stale test_fp!)
    if old_meta.get("test_fp") is not None and all(old_meta["test_fp"].get(k) == v for k, v in shared_fp.items()):
        for keep_k in ("test_fp", "ckpt_hashes", "dist_check"):
            if keep_k in old_meta:
                meta_save[keep_k] = old_meta[keep_k]

    # 2. Build Test1000 proposals when requested
    if need_test and not test_valid:
        test_fams = []
        ckpt_hashes_all = {}
        for fi, cp in enumerate(test_caches):
            p_abs = ROOT / cp
            with open(p_abs, "rb") as f:
                tf = pickle.load(f)
            if "local_geom" in tf:
                assert tf["local_geom"] == local_geom and tf.get("img_hw") == [704, 1280], f"Test cache geom mismatch: {p_abs}"
            elif local_geom != LEGACY_DEFAULT_LOCAL_GEOM:
                raise ValueError(f"Legacy Test cache {p_abs} incompatible with local_geom={local_geom}")
            if isinstance(tf.get("ckpt_hashes"), dict):
                for ck_str, saved_sha in tf["ckpt_hashes"].items():
                    ck_p = Path(ck_str)
                    if ck_p.is_file():
                        assert sha256_file(ck_p) == saved_sha, f"Test cache ckpt hash mismatch: {ck_p}"
                ckpt_hashes_all[tf.get("prefix", str(fi))] = tf["ckpt_hashes"]
            test_fams.append(tf)

        all_test_imgs = sorted(p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        assert len(all_test_imgs) == 1000
        test_locs = [
            {k: make_family_local_views(test_fams[fi]["folds"][k], local_cfg, drop_local_cls=(8, 10)) for k in range(5)}
            for fi in range(n_fams)
        ]

        test_props: list[dict] = []
        test_vis_rel = Path("data/Test1000/visible")
        for idx, p in enumerate(all_test_imgs):
            rec0 = test_fams[0]["folds"][0][idx]
            for fi in range(n_fams):
                for k in range(5):
                    assert test_fams[fi]["folds"][k][idx]["stem"] == p.stem, f"Test stem mismatch fam={fi} fold={k}"
            views, v_fids, v_hf, v_ws = [], [], [], []
            for fi in range(n_fams):
                wf = float(family_weights[fi])
                fam_orig_agg = wbf_weighted(
                    [test_locs[fi][k][idx] for k in range(5)],
                    weights=[1.0] * 5,
                    iou_thr=wbf_iou,
                    max_det=200,
                    score_mode=collapse_score_mode,
                )
                views.append(fam_orig_agg)
                v_fids.append(fi)
                v_hf.append(False)
                v_ws.append(wf)
                if use_hflip:
                    fam_hf_agg = wbf_weighted(
                        [test_fams[fi]["folds"][k][idx]["hflip_g"][:200] for k in range(5)],
                        weights=[1.0] * 5,
                        iou_thr=wbf_iou,
                        max_det=200,
                        score_mode=collapse_score_mode,
                    )
                    views.append(fam_hf_agg)
                    v_fids.append(fi)
                    v_hf.append(True)
                    v_ws.append(wf * hflip_ratio)
            preds, feats = cluster_image_with_features(
                views, v_fids, v_hf, v_ws, n_fams, rec0["hw"], rec0["ext"] == ".jpg", iou_thr=wbf_iou, max_det=max_det_keep
            )
            priors = feats[:, PRIOR_COLS].astype(np.float32) if len(feats) else np.zeros((0, PRIOR_DIM), dtype=np.float32)
            rel_p = (test_vis_rel / p.name).as_posix()
            test_props.append(
                {
                    "stem": p.stem,
                    "ext": p.suffix.lower(),
                    "sub": rec0["sub"],
                    "hw": rec0["hw"],
                    "vis_relpath": rel_p,
                    "preds": preds.astype(np.float32),
                    "priors": priors,
                }
            )
            if (idx + 1) % 250 == 0:
                print(f"  Built Test1000 proposals {idx+1}/1000 ({monotonic()-t0:.1f}s)", flush=True)

        # Full 12-dim OOF vs Test1000 Top-K distribution audit
        oof_p_all = np.concatenate([r["priors"][:top_k_dist] for k in range(5) for r in oof_props[k] if len(r["priors"])], axis=0)
        test_p_all = np.concatenate([r["priors"][:top_k_dist] for r in test_props if len(r["priors"])], axis=0)
        dist_check = {}
        for col_i, cname in enumerate(PRIOR_NAMES):
            oq = [round(float(v), 4) for v in np.percentile(oof_p_all[:, col_i], [25, 50, 75])]
            tq = [round(float(v), 4) for v in np.percentile(test_p_all[:, col_i], [25, 50, 75])]
            dist_check[cname] = {
                "oof_mean": round(float(oof_p_all[:, col_i].mean()), 4),
                "test_mean": round(float(test_p_all[:, col_i].mean()), 4),
                "oof_p25_50_75": oq,
                "test_p25_50_75": tq,
                "p50_diff": round(tq[1] - oq[1], 4),
            }
        print(f"  [Proposal Dist Check Top-{top_k_dist} OOF vs Test1000] base_logit={dist_check['base_logit']} is_jpg={dist_check['is_jpg']}", flush=True)
        if abs(dist_check["base_logit"]["p50_diff"]) > 0.5:
            msg = f"Significant OOF vs Test base_logit p50 shift = {dist_check['base_logit']['p50_diff']:+.4f} (> 0.5)!"
            if strict_dist:
                raise RuntimeError(msg)
            print(f"  [WARN] {msg}", flush=True)

        tmp = test_out.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(test_props, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(test_out)

        meta_save["test_fp"] = test_fp
        meta_save["ckpt_hashes"] = ckpt_hashes_all
        meta_save["dist_check"] = dist_check

    meta_out.write_text(json.dumps(meta_save, indent=2) + "\n", encoding="utf-8")
    print(f"Saved proposal cache(s) in {out_dir} ({monotonic()-t0:.1f}s)", flush=True)
    return oof_out, (test_out if need_test else None)


class ImageGroupedROIDataset(Dataset):
    """Loads 1 native RGB+IR image per item and crops Top-K proposals + jittered GTs in RAM (zero disk cache)."""

    def __init__(
        self,
        records: list[dict],
        prior_mean: np.ndarray,
        prior_std: np.ndarray,
        top_k: int = 60,
        jitter_per_gt: int = 2,
        max_jitter_per_img: int = 16,
        tight_gt_prob: float = 0.0,
        train: bool = True,
        zero_ir: bool = False,
        seed: int = 20261217,
    ):
        self.records = records
        self.prior_mean = prior_mean.astype(np.float32)
        self.prior_std = np.maximum(prior_std.astype(np.float32), 1e-4)
        self.top_k = top_k
        self.jitter_per_gt = jitter_per_gt
        self.max_jitter_per_img = max_jitter_per_img
        self.tight_gt_prob = float(tight_gt_prob)
        self.train = train
        self.zero_ir = zero_ir
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        rgb, ir = read_rgb_ir_arrays(resolve_vis_path(rec))
        h, w = rgb.shape[:2]
        assert (h, w) == tuple(rec["hw"]), f"Image shape mismatch for {rec['stem']}: {(h, w)} vs {rec['hw']}"

        preds = rec["preds"][: self.top_k]
        priors = rec["priors"][: self.top_k]
        n_real = len(preds)

        # Deterministic per-(seed, epoch, idx) RNG independent of num_workers
        rng = random.Random((self.seed * 1000003 + self.epoch * 10007 + idx * 9973) & 0xFFFFFFFF) if self.train else None
        drop_ir = self.zero_ir or (self.train and rng.random() < 0.15)

        crops, geoms, cls_ids, prior_vecs = [], [], [], []
        is_real_list, y_coco_q_list, y_vis_iou_list = [], [], []
        box_mask_list, prop_boxes_list, gt_boxes_list, delta_tgt_list = [], [], [], []

        for i in range(n_real):
            box = preds[i, :4].astype(np.float32)
            ci = int(preds[i, 5])
            crop, geom, axis_x, box_c = extract_7ch_roi_crop(rgb, ir, box, zero_ir=drop_ir)
            p_norm = (priors[i] - self.prior_mean) / self.prior_std
            y_cq = float(rec["y_coco_q"][i]) if "y_coco_q" in rec else 0.0
            m_iou = float(rec["max_iou"][i]) if "max_iou" in rec else 0.0
            gt_b = rec["best_gt"][i].astype(np.float32) if "best_gt" in rec else np.zeros(4, dtype=np.float32)
            delta_raw = compute_box_delta(box_c, gt_b) if m_iou >= 0.40 else np.zeros(4, dtype=np.float32)
            has_box_sup = bool(m_iou >= 0.40 and float(np.abs(delta_raw).max()) <= BOX_DELTA_CLAMP)
            delta_t = delta_raw if has_box_sup else np.zeros(4, dtype=np.float32)

            prop_out = box_c
            gt_out = gt_b
            if self.train and rng.random() < 0.5:
                # Mirror crop, clamped prop_box, and gt_box across the EXACT crop axis_x = ix0 + 0.5*s_int
                crop = crop[:, :, ::-1].copy()
                delta_t = flip_delta_x(delta_t)
                prop_out = mirror_box_x(box_c, axis_x)
                gt_out = mirror_box_x(gt_b, axis_x)

            crops.append(crop)
            geoms.append(geom)
            cls_ids.append(ci)
            prior_vecs.append(p_norm)
            is_real_list.append(1.0)
            y_coco_q_list.append(y_cq)
            y_vis_iou_list.append(m_iou)
            box_mask_list.append(1.0 if has_box_sup else 0.0)
            prop_boxes_list.append(prop_out)
            gt_boxes_list.append(gt_out)
            delta_tgt_list.append(delta_t)

        # Synthetic jittered GT crops (training only): feed ONLY BoxRefinerHead & VisualAuxHead (is_real=0.0)
        if self.train and self.jitter_per_gt > 0 and len(rec.get("gt", [])):
            gt_arr = rec["gt"]
            gt_cls = rec["gt_cls"]
            order = list(range(len(gt_arr)))
            order.sort(key=lambda j: (0 if int(gt_cls[j]) in (1, 4, 7, 10, 11) else 1, rng.random()))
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
                    gt_b = gt_arr[gi].astype(np.float32)
                    ci = int(gt_cls[gi])
                    j_iou = float(_overlap(jb[None, :], gt_b[None, :])[0, 0])
                    crop, geom, axis_x, jb_c = extract_7ch_roi_crop(rgb, ir, jb, zero_ir=drop_ir)
                    delta_t = compute_box_delta(jb_c, gt_b)
                    prop_out = jb_c
                    gt_out = gt_b
                    if rng.random() < 0.5:
                        crop = crop[:, :, ::-1].copy()
                        delta_t = flip_delta_x(delta_t)
                        prop_out = mirror_box_x(jb_c, axis_x)
                        gt_out = mirror_box_x(gt_b, axis_x)
                    crops.append(crop)
                    geoms.append(geom)
                    cls_ids.append(ci)
                    prior_vecs.append(np.zeros(PRIOR_DIM, dtype=np.float32))
                    is_real_list.append(0.0)
                    y_coco_q_list.append(0.0)
                    y_vis_iou_list.append(j_iou)
                    box_mask_list.append(1.0)
                    prop_boxes_list.append(prop_out)
                    gt_boxes_list.append(gt_out)
                    delta_tgt_list.append(delta_t)
                    added += 1

        if not crops:
            return {
                "img_idx": idx,
                "n_real": 0,
                "crops": torch.zeros((0, 7, CROP_SIZE, CROP_SIZE), dtype=torch.float32),
                "geoms": torch.zeros((0, GEOM_DIM), dtype=torch.float32),
                "cls_ids": torch.zeros((0,), dtype=torch.long),
                "priors": torch.zeros((0, PRIOR_DIM), dtype=torch.float32),
                "is_real": torch.zeros((0,), dtype=torch.float32),
                "y_coco_q": torch.zeros((0,), dtype=torch.float32),
                "y_vis_iou": torch.zeros((0,), dtype=torch.float32),
                "box_mask": torch.zeros((0,), dtype=torch.float32),
                "prop_boxes": torch.zeros((0, 4), dtype=torch.float32),
                "gt_boxes": torch.zeros((0, 4), dtype=torch.float32),
                "delta_tgt": torch.zeros((0, 4), dtype=torch.float32),
            }

        return {
            "img_idx": idx,
            "n_real": n_real,
            "crops": torch.from_numpy(np.stack(crops, axis=0)),
            "geoms": torch.from_numpy(np.stack(geoms, axis=0)),
            "cls_ids": torch.tensor(cls_ids, dtype=torch.long),
            "priors": torch.from_numpy(np.stack(prior_vecs, axis=0)),
            "is_real": torch.tensor(is_real_list, dtype=torch.float32),
            "y_coco_q": torch.tensor(y_coco_q_list, dtype=torch.float32),
            "y_vis_iou": torch.tensor(y_vis_iou_list, dtype=torch.float32),
            "box_mask": torch.tensor(box_mask_list, dtype=torch.float32),
            "prop_boxes": torch.from_numpy(np.stack(prop_boxes_list, axis=0)),
            "gt_boxes": torch.from_numpy(np.stack(gt_boxes_list, axis=0)),
            "delta_tgt": torch.from_numpy(np.stack(delta_tgt_list, axis=0)),
        }


def collate_roi_images(batch: list[dict]) -> dict:
    """Flatten variable-count image ROI groups into one contiguous tensor batch."""
    keys = ("crops", "geoms", "cls_ids", "priors", "is_real", "y_coco_q", "y_vis_iou", "box_mask", "prop_boxes", "gt_boxes", "delta_tgt")
    out = {k: torch.cat([b[k] for b in batch], dim=0) for k in keys}
    out["img_indices"] = [b["img_idx"] for b in batch]
    out["counts"] = [int(b["crops"].shape[0]) for b in batch]
    return out


class DualRGBIRMaskStem(nn.Module):
    """Decoupled 7-ch stem: pretrained RGB conv stays at lr_backbone while zero-init IR+Mask conv gets lr_head."""

    def __init__(self, rgb_conv: nn.Conv2d):
        super().__init__()
        self.rgb_conv = rgb_conv
        self.aux_conv = nn.Conv2d(
            in_channels=4,
            out_channels=rgb_conv.out_channels,
            kernel_size=rgb_conv.kernel_size,
            stride=rgb_conv.stride,
            padding=rgb_conv.padding,
            bias=False,
        )
        nn.init.zeros_(self.aux_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rgb_conv(x[:, :3]) + self.aux_conv(x[:, 3:7])


class CascadeROIVisualRefiner(nn.Module):
    """7-channel ConvNeXt-Small/Base visual ROI refiner with 4x4 spatial box head and decoupled quality heads."""

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        arch_ver: str = "v1",
        pretrained: bool = True,
        num_classes: int = 12,
        prior_drop_p: float = 0.30,
        stochastic_depth_prob: float = 0.15,
    ):
        super().__init__()
        if arch_ver not in ("v1", "v2"):
            raise ValueError(f"Unsupported arch_ver={arch_ver!r}")
        self.arch_ver = arch_ver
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

        # Zero-shock decoupled 7-channel stem: RGB retains exact ImageNet weights & lr_backbone; IR+Mask zero-init & lr_head
        net.features[0][0] = DualRGBIRMaskStem(net.features[0][0])

        self.features = net.features
        self.avgpool = net.avgpool
        self.norm = nn.LayerNorm(feat_dim)
        self.cls_emb = nn.Embedding(num_classes, 32)
        self.prior_drop_p = float(prior_drop_p)

        if arch_ver == "v1":
            # v1: 4x4 spatial layout from 7x7 Stage-4 feature map
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(feat_dim, 96, kernel_size=1, bias=False),
                nn.GroupNorm(16, 96),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            spatial_dim = 96 * 16  # 1536
        else:
            # v2: Multi-scale FPN (Stage-2 28x28 Stride-8 + Stage-3 14x14 + Stage-4 7x7) -> 8x8 high-res spatial layout
            s2_dim, s3_dim = feat_dim // 4, feat_dim // 2
            self.lat_s2 = nn.Conv2d(s2_dim, 64, kernel_size=1, bias=False)
            self.lat_s3 = nn.Conv2d(s3_dim, 64, kernel_size=1, bias=False)
            self.lat_s4 = nn.Conv2d(feat_dim, 64, kernel_size=1, bias=False)
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(192, 48, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, 48),
                nn.GELU(),
            )
            spatial_dim = 48 * 64  # 3072

        # Pure visual + spatial + crop geometry + class box refiner (zero first-stage prior shortcut; zero-init output)
        self.box_head = nn.Sequential(
            nn.Linear(spatial_dim + GEOM_DIM + 32, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 4),
        )
        nn.init.zeros_(self.box_head[-1].weight)
        nn.init.zeros_(self.box_head[-1].bias)

        vis_in = feat_dim + GEOM_DIM + 32
        # Pure visual auxiliary quality head (forces visual backbone to distinguish TP/FP and exact IoU)
        self.vis_aux_head = nn.Sequential(
            nn.Linear(vis_in, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 2),
        )

        # Fused visual + geometry + structural prior quality head (trained ONLY on real OOF proposals)
        self.fused_head = nn.Sequential(
            nn.Linear(vis_in + PRIOR_DIM, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, crops: torch.Tensor, geoms: torch.Tensor, cls_ids: torch.Tensor, priors: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.arch_ver == "v1":
            fmap = self.features(crops)  # (N, C, 7, 7)
            spatial = self.spatial_proj(fmap).flatten(1)
        else:
            x = self.features[0](crops)
            x = self.features[1](x)
            x = self.features[2](x)
            f_s2 = self.features[3](x)   # (N, C/4, 28, 28) Stride-8
            x = self.features[4](f_s2)
            f_s3 = self.features[5](x)   # (N, C/2, 14, 14) Stride-16
            x = self.features[6](f_s3)
            fmap = self.features[7](x)   # (N, C, 7, 7) Stride-32
            p2 = F.adaptive_avg_pool2d(self.lat_s2(f_s2), (8, 8))
            p3 = F.adaptive_avg_pool2d(self.lat_s3(f_s3), (8, 8))
            p4 = F.interpolate(self.lat_s4(fmap), size=(8, 8), mode="bilinear", align_corners=False)
            spatial = self.spatial_proj(torch.cat([p2, p3, p4], dim=1)).flatten(1)

        pooled = self.norm(self.avgpool(fmap).flatten(1))
        ce = self.cls_emb(cls_ids)

        delta = BOX_DELTA_CLAMP * torch.tanh(self.box_head(torch.cat([spatial, geoms, ce], dim=-1)))
        vis_f = torch.cat([pooled, geoms, ce], dim=-1)
        vis_out = self.vis_aux_head(vis_f)

        p_in = priors
        if self.training and self.prior_drop_p > 0.0:
            keep = (torch.rand((priors.shape[0], 1), device=priors.device) >= self.prior_drop_p).to(priors.dtype)
            p_in = priors * keep
        fused_out = self.fused_head(torch.cat([vis_f, p_in], dim=-1))

        return {
            "delta": delta,
            "vis_tp_logit": vis_out[:, 0],
            "vis_iou_logit": vis_out[:, 1],
            "fused_tp_logit": fused_out[:, 0],
            "fused_q_logit": fused_out[:, 1],
        }


def compute_refiner_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    is_real = batch["is_real"].float()
    box_mask = batch["box_mask"].float()
    y_cq = batch["y_coco_q"].float()
    y_viou = batch["y_vis_iou"].float().clamp(0.0, 1.0)
    prop_b = batch["prop_boxes"].float()
    gt_b = batch["gt_boxes"].float()
    delta_t = batch["delta_tgt"].float().clamp(-BOX_DELTA_CLAMP, BOX_DELTA_CLAMP)

    # 1. Pure visual auxiliary loss (all samples: real proposals + jittered GTs)
    y_vis_tp = (y_viou >= 0.50).float()
    loss_vis = 0.5 * F.binary_cross_entropy_with_logits(out["vis_tp_logit"].float(), y_vis_tp) + 0.5 * F.binary_cross_entropy_with_logits(
        out["vis_iou_logit"].float(), y_viou
    )

    # 2. Fused quality loss (ONLY real OOF proposals; zero when batch has no real proposals)
    real_sum = is_real.sum()
    if float(real_sum.detach()) > 0.0:
        y_real_tp = (y_cq > 0.0).float()
        l_ftp = F.binary_cross_entropy_with_logits(out["fused_tp_logit"].float(), y_real_tp, reduction="none")
        l_fq = F.binary_cross_entropy_with_logits(out["fused_q_logit"].float(), y_cq.clamp(0.0, 1.0), reduction="none")
        loss_fused = ((0.4 * l_ftp + 0.6 * l_fq) * is_real).sum() / real_sum
    else:
        loss_fused = out["fused_tp_logit"].new_zeros((), dtype=torch.float32)

    # 3. Box refinement loss (GIoU + SmoothL1 in fp32, ONLY on valid positive boxes)
    box_sum = box_mask.sum()
    if float(box_sum.detach()) > 0.0:
        bw = (prop_b[:, 2] - prop_b[:, 0]).clamp(min=1.0)
        bh = (prop_b[:, 3] - prop_b[:, 1]).clamp(min=1.0)
        d = out["delta"].float()
        pred_b = torch.stack(
            [
                prop_b[:, 0] + d[:, 0] * bw,
                prop_b[:, 1] + d[:, 1] * bh,
                prop_b[:, 2] + d[:, 2] * bw,
                prop_b[:, 3] + d[:, 3] * bh,
            ],
            dim=-1,
        )
        l_giou = pairwise_giou_loss(pred_b, gt_b)
        l_sl1 = F.smooth_l1_loss(d, delta_t, beta=0.05, reduction="none").mean(dim=-1)
        loss_box = ((l_giou + 2.0 * l_sl1) * box_mask).sum() / box_sum
    else:
        loss_box = out["delta"].new_zeros((), dtype=torch.float32)

    total = loss_fused + 0.5 * loss_vis + 1.5 * loss_box
    stats = {
        "tot": float(total.detach()),
        "fused": float(loss_fused.detach()),
        "vis": float(loss_vis.detach()),
        "box": float(loss_box.detach()),
    }
    return total, stats


@torch.no_grad()
def predict_records(
    model: nn.Module,
    records: list[dict],
    prior_mean: np.ndarray,
    prior_std: np.ndarray,
    top_k: int = 60,
    img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
    use_hflip_tta: bool = True,
    zero_ir: bool = False,
) -> list[dict]:
    """Run memory-bounded batched native-resolution ROI refinement inference."""
    model.eval()
    ds = ImageGroupedROIDataset(
        records,
        prior_mean=prior_mean,
        prior_std=prior_std,
        top_k=top_k,
        jitter_per_gt=0,
        train=False,
        zero_ir=zero_ir,
    )
    loader_kw = {
        "batch_size": img_batch,
        "shuffle": False,
        "num_workers": workers,
        "collate_fn": collate_roi_images,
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
                    "delta": np.zeros((0, 4), dtype=np.float32),
                    "p_tp": np.zeros((0,), dtype=np.float32),
                    "p_q": np.zeros((0,), dtype=np.float32),
                }
            continue

        d_chunks, tp_chunks, q_chunks = [], [], []
        for s in range(0, n_tot, max_crop_batch):
            e = min(n_tot, s + max_crop_batch)
            crops_g = crops[s:e].cuda(non_blocking=True)
            geoms_g = batch["geoms"][s:e].cuda(non_blocking=True)
            cls_g = batch["cls_ids"][s:e].cuda(non_blocking=True)
            pri_g = batch["priors"][s:e].cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1 = model(crops_g, geoms_g, cls_g, pri_g)
                delta = o1["delta"].float()
                p_tp = torch.sigmoid(o1["fused_tp_logit"].float())
                p_q = torch.sigmoid(o1["fused_q_logit"].float())
                if use_hflip_tta:
                    o2 = model(torch.flip(crops_g, dims=[-1]), geoms_g, cls_g, pri_g)
                    d2 = o2["delta"].float()
                    d2_unflip = torch.stack([-d2[:, 2], d2[:, 1], -d2[:, 0], d2[:, 3]], dim=-1)
                    delta = 0.5 * (delta + d2_unflip)
                    p_tp = 0.5 * (p_tp + torch.sigmoid(o2["fused_tp_logit"].float()))
                    p_q = 0.5 * (p_q + torch.sigmoid(o2["fused_q_logit"].float()))
            d_chunks.append(delta.detach().cpu().numpy())
            tp_chunks.append(p_tp.detach().cpu().numpy())
            q_chunks.append(p_q.detach().cpu().numpy())

        delta_np = np.concatenate(d_chunks, axis=0)
        tp_np = np.concatenate(tp_chunks, axis=0)
        q_np = np.concatenate(q_chunks, axis=0)

        offset = 0
        for ii, cnt in zip(batch["img_indices"], batch["counts"]):
            out_per_img[ii] = {
                "delta": delta_np[offset : offset + cnt],
                "p_tp": tp_np[offset : offset + cnt],
                "p_q": q_np[offset : offset + cnt],
            }
            offset += cnt

    return out_per_img


def blend_refined_predictions(
    records: list[dict],
    roi_outs: list[dict],
    alpha: float,
    beta: float,
    gamma: float = 0.35,
) -> list[np.ndarray]:
    """Blend first-stage proposals with visual refiner score & box delta, then re-apply postproc."""
    blended = []
    for rec, ro in zip(records, roi_outs):
        pr = rec["preds"].copy()
        nk = len(ro["delta"])
        if nk > 0 and len(pr) > 0:
            if beta > 0.0:
                pr[:nk, :4] = apply_box_delta_np(pr[:nk, :4], ro["delta"], rec["hw"], beta=beta, preserve_min_max_side=12.0)
            if alpha > 0.0:
                base_sc = np.clip(pr[:nk, 4], 1e-4, 1.0 - 1e-4)
                base_logit = np.log(base_sc / (1.0 - base_sc))
                ref_sc = np.clip((ro["p_tp"] ** gamma) * (ro["p_q"] ** (1.0 - gamma)), 1e-4, 1.0 - 1e-4)
                ref_logit = np.log(ref_sc / (1.0 - ref_sc))
                new_logit = (1.0 - alpha) * base_logit + alpha * ref_logit
                pr[:nk, 4] = 1.0 / (1.0 + np.exp(-np.clip(new_logit, -15.0, 15.0)))
        pr = apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100)
        blended.append(pr)
    return blended


def eval_refiner_on_records(records: list[dict], roi_outs: list[dict], alpha: float, beta: float, gamma: float = 0.35) -> tuple[dict, dict, float]:
    preds = blend_refined_predictions(records, roi_outs, alpha=alpha, beta=beta, gamma=gamma)
    ev_recs = [
        {"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": p, "sub": r["sub"]}
        for r, p in zip(records, preds)
    ]
    m = compute_metrics(ev_recs)
    nt = round(float(np.mean([m["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"])), 5)
    return m, summarize(m), nt


def write_submission_zip(
    records: list[dict],
    final_preds: list[np.ndarray],
    export_dir: Path,
    expected_count: int = 1000,
) -> dict:
    """Atomically write and strictly verify YOLO-format submission zip (testable on both 1000-img Test & small dry-run)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    expected = {f"{r['stem']}.txt" for r in records}
    assert len(expected) == expected_count, f"Expected {expected_count} unique stems, got {len(expected)}"

    staged = export_dir / "results.zip.tmp"
    dest = export_dir / "results.zip"
    written = set()
    class_counts, high_conf_counts = Counter(), Counter()
    empties = at_cap = 0

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for rec, fused in zip(records, final_preds):
            h, w = rec["hw"]
            name = f"{rec['stem']}.txt"
            if len(fused):
                corners = np.clip(fused[:, :4] / np.array([w, h, w, h], dtype=np.float32), 0.0, 1.0)
                xy = (corners[:, :2] + corners[:, 2:]) / 2.0
                wh = corners[:, 2:] - corners[:, :2]
                scores = np.clip(fused[:, 4], 0.0, 1.0)
                keep = (wh > 0.0).all(axis=1)
                values = np.column_stack((fused[:, 5], xy, wh, scores))[keep]
            else:
                values = np.zeros((0, 6), dtype=np.float32)

            assert 0 <= len(values) <= 100 and np.isfinite(values).all(), f"Invalid predictions for {name}"
            if len(values):
                assert ((values[:, 0] >= 0) & (values[:, 0] < len(CLASS_NAMES))).all(), f"Class out of range in {name}"
                assert ((values[:, 1:6] >= 0.0) & (values[:, 1:6] <= 1.0)).all(), f"Normalized xywh/score out of [0,1] in {name}"
            lines = [f"{int(row[0])} " + " ".join(f"{val:.9g}" for val in row[1:]) for row in values]
            archive.writestr(name, "\n".join(lines) + ("\n" if lines else ""))
            written.add(name)
            class_counts.update(int(row[0]) for row in values)
            high_conf_counts.update(int(row[0]) for row in values if row[5] >= 0.25)
            empties += int(len(values) == 0)
            at_cap += int(len(values) == 100)

    assert written == expected
    with ZipFile(staged) as archive:
        names = archive.namelist()
        assert set(names) == expected and len(names) == expected_count and archive.testzip() is None
    staged.replace(dest)
    return {
        "files": len(written),
        "empty_files": empties,
        "images_at_box_cap": at_cap,
        "boxes": int(sum(class_counts.values())),
        "boxes_conf_ge_025": int(sum(high_conf_counts.values())),
        "category_box_counts_conf_ge_025": {str(i): int(high_conf_counts[i]) for i in range(len(CLASS_NAMES))},
        "zip_bytes": dest.stat().st_size,
        "zip_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


def _load_ckpt_weights_fp32(ckpt_path: Path) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ck["model_state_dict"] = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model_state_dict"].items()}
    return ck


def train_one_fold(
    fold: int,
    oof_props: dict[int, list[dict]],
    run_root: Path,
    backbone_name: str = "convnext_small",
    arch_ver: str = "v1",
    tight_gt_prob: float = 0.0,
    epochs: int = 12,
    img_batch: int = 2,
    grad_accum: int = 2,
    eval_img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
    lr_backbone: float = 5e-5,
    lr_head: float = 5e-4,
    top_k: int = 60,
    seed: int = 20261217,
) -> dict:
    seed_everything(seed + fold)
    weights_dir = run_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    fold_dir = run_root / f"f{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_recs = [r for k in range(5) if k != fold for r in oof_props[k]]
    val_recs = oof_props[fold]

    # Fit prior z-score stats STRICTLY on training folds only (at exact same top_k as eval)
    tr_priors = np.concatenate([r["priors"][:top_k] for r in train_recs if len(r["priors"])], axis=0)
    prior_mean = tr_priors.mean(axis=0).astype(np.float32)
    prior_std = np.maximum(tr_priors.std(axis=0), 1e-4).astype(np.float32)

    train_ds = ImageGroupedROIDataset(
        train_recs,
        prior_mean=prior_mean,
        prior_std=prior_std,
        top_k=top_k,
        jitter_per_gt=2,
        max_jitter_per_img=16,
        tight_gt_prob=tight_gt_prob,
        train=True,
        seed=seed + fold,
    )
    loader_kw = {
        "batch_size": img_batch,
        "shuffle": True,
        "num_workers": workers,
        "collate_fn": collate_roi_images,
        "pin_memory": True,
        "drop_last": False,
    }
    if workers > 0:
        loader_kw["worker_init_fn"] = _worker_init_fn
        loader_kw["prefetch_factor"] = 1
    train_loader = DataLoader(train_ds, **loader_kw)

    model = CascadeROIVisualRefiner(backbone_name=backbone_name, arch_ver=arch_ver, pretrained=True, num_classes=len(CLASS_NAMES)).cuda()
    # Only zero-init IR+Mask aux_conv gets lr_head; pretrained RGB rgb_conv stays gently at lr_backbone
    aux_stem_params, bb_params, hd_params = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("features.0.0.aux_conv."):
            aux_stem_params.append(p)
        elif n.startswith("features.") or n.startswith("norm."):
            bb_params.append(p)
        else:
            hd_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_backbone},
            {"params": aux_stem_params, "lr": lr_head},
            {"params": hd_params, "lr": lr_head},
        ],
        weight_decay=1e-4,
    )
    opt_steps_per_ep = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_steps = max(1, epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    zero_outs = [{"delta": np.zeros((0, 4), np.float32), "p_tp": np.zeros((0,), np.float32), "p_q": np.zeros((0,), np.float32)} for _ in val_recs]
    _, s_base, nt_base = eval_refiner_on_records(val_recs, zero_outs, alpha=0.0, beta=0.0)
    print(f"\n=== [Fold {fold}] Baseline 3-Fam OOF: {s_base} | no_tri={nt_base:.5f} (train={len(train_recs)}, val={len(val_recs)}, top_k={top_k}) ===", flush=True)

    csv_path = fold_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        csv.writer(cf).writerow(["epoch", "loss_tot", "loss_fused", "loss_vis", "loss_box", "val_mAP", "val_m75", "val_d9", "val_notri", "sec"])

    best_map = -1.0
    best_path = weights_dir / f"f{fold}_best.pt"
    last_path = weights_dir / f"f{fold}_last.pt"

    for epoch in range(1, epochs + 1):
        t0 = monotonic()
        train_ds.set_epoch(epoch)
        model.train()
        sums = {"tot": 0.0, "fused": 0.0, "vis": 0.0, "box": 0.0}
        nb = 0
        optimizer.zero_grad(set_to_none=True)
        for bi, batch in enumerate(train_loader, start=1):
            if len(batch["crops"]) == 0:
                continue
            batch_g = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch_g["crops"], batch_g["geoms"], batch_g["cls_ids"], batch_g["priors"])
                loss, st = compute_refiner_loss(out, batch_g)
            (loss / float(max(1, grad_accum))).backward()
            for k in sums:
                sums[k] += st[k]
            nb += 1
            if (bi % max(1, grad_accum) == 0) or (bi == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avgs = {k: sums[k] / max(1, nb) for k in sums}
        roi_outs = predict_records(
            model, val_recs, prior_mean, prior_std, top_k=top_k, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=False
        )
        _, s_ep, nt_ep = eval_refiner_on_records(val_recs, roi_outs, alpha=0.10, beta=0.10, gamma=0.35)
        dt = monotonic() - t0
        with open(csv_path, "a", newline="", encoding="utf-8") as cf:
            csv.writer(cf).writerow(
                [epoch, round(avgs["tot"], 4), round(avgs["fused"], 4), round(avgs["vis"], 4), round(avgs["box"], 4), s_ep["mAP50-95"], s_ep["mAP75"], s_ep["dense9"], nt_ep, round(dt, 1)]
            )

        # Save pure tensor payload (compatible with weights_only=True) atomically
        bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
        payload = {
            "epoch": epoch,
            "fold": fold,
            "backbone": backbone_name,
            "arch_ver": arch_ver,
            "top_k": top_k,
            "prior_mean": torch.from_numpy(prior_mean),
            "prior_std": torch.from_numpy(prior_std),
            "val_mAP50-95": float(s_ep["mAP50-95"]),
            "model_state_dict": bf16_sd,
        }
        tmp_last = last_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_last)
        tmp_last.replace(last_path)

        marker = ""
        if s_ep["mAP50-95"] > best_map:
            best_map = s_ep["mAP50-95"]
            tmp_best = best_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_best)
            tmp_best.replace(best_path)
            marker = " *BEST*"

        print(
            f"  [F{fold} {arch_ver}] Ep {epoch:02d}/{epochs} | loss={avgs['tot']:.4f} (f={avgs['fused']:.4f} v={avgs['vis']:.4f} b={avgs['box']:.4f}) | "
            f"val(a=.10,b=.10)={s_ep['mAP50-95']:.5f} (75={s_ep['mAP75']:.4f} d9={s_ep['dense9']:.5f} nt={nt_ep:.5f}) | {dt:.1f}s{marker}",
            flush=True,
        )

    if not best_path.is_file():
        best_path = last_path
    # Evaluate BOTH best.pt (val-fold early stop) and last.pt (unbiased fixed epoch) with HFlip TTA
    ck_best = _load_ckpt_weights_fp32(best_path)
    model.load_state_dict(ck_best["model_state_dict"], strict=True)
    best_roi_outs = predict_records(
        model, val_recs, prior_mean, prior_std, top_k=top_k, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True, zero_ir=False
    )

    ck_last = _load_ckpt_weights_fp32(last_path)
    model.load_state_dict(ck_last["model_state_dict"], strict=True)
    last_roi_outs = predict_records(
        model, val_recs, prior_mean, prior_std, top_k=top_k, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True, zero_ir=False
    )
    noir_outs = predict_records(
        model, val_recs, prior_mean, prior_std, top_k=top_k, img_batch=eval_img_batch, max_crop_batch=max_crop_batch, workers=workers, use_hflip_tta=True, zero_ir=True
    )

    for fname, obj in (("val_roi_preds_best.pkl", best_roi_outs), ("val_roi_preds_last.pkl", last_roi_outs)):
        pred_tmp = fold_dir / f"{fname}.tmp"
        with open(pred_tmp, "wb") as f:
            pickle.dump({"top_k": top_k, "stems": [r["stem"] for r in val_recs], "outs": obj}, f, protocol=pickle.HIGHEST_PROTOCOL)
        pred_tmp.replace(fold_dir / fname)

    # Diagnostic disentangled 4-way ablation on last.pt (unbiased fixed epoch) with fine small-step grid
    _, s_sc_only, nt_sc = max(
        (eval_refiner_on_records(val_recs, last_roi_outs, alpha=a, beta=0.0) for a in (0.05, 0.10, 0.15, 0.20)),
        key=lambda x: x[1]["mAP50-95"],
    )
    _, s_bx_only, nt_bx = max(
        (eval_refiner_on_records(val_recs, last_roi_outs, alpha=0.0, beta=b) for b in (0.05, 0.10, 0.15, 0.20, 0.30)),
        key=lambda x: x[1]["mAP50-95"],
    )
    best_both = None
    for a in (0.05, 0.10, 0.15, 0.20):
        for b in (0.05, 0.10, 0.15, 0.20, 0.30):
            m_ab, s_ab, nt_ab = eval_refiner_on_records(val_recs, last_roi_outs, alpha=a, beta=b)
            if best_both is None or s_ab["mAP50-95"] > best_both[2]["mAP50-95"]:
                best_both = (a, b, s_ab, nt_ab, m_ab)
    a_best, b_best, s_both, nt_both, m_both = best_both
    _, s_noir, nt_noir = eval_refiner_on_records(val_recs, noir_outs, alpha=a_best, beta=b_best)
    _, s_best_ab, nt_best_ab = eval_refiner_on_records(val_recs, best_roi_outs, alpha=a_best, beta=b_best)

    report = {
        "fold": fold,
        "arch_ver": arch_ver,
        "tight_gt_prob": tight_gt_prob,
        "best_epoch": int(ck_best["epoch"]),
        "last_epoch": int(ck_last["epoch"]),
        "note": "Diagnostic fold ablation on unbiased last.pt over small-step grid.",
        "base": {**s_base, "no_tri": nt_base},
        "score_only_last": {**s_sc_only, "no_tri": nt_sc, "gain": round(s_sc_only["mAP50-95"] - s_base["mAP50-95"], 5)},
        "box_only_last": {**s_bx_only, "no_tri": nt_bx, "gain": round(s_bx_only["mAP50-95"] - s_base["mAP50-95"], 5)},
        "both_last": {
            "alpha": a_best,
            "beta": b_best,
            **s_both,
            "no_tri": nt_both,
            "gain": round(s_both["mAP50-95"] - s_base["mAP50-95"], 5),
            "mAP75_gain": round(s_both["mAP75"] - s_base["mAP75"], 4),
            "dense9_gain": round(s_both["dense9"] - s_base["dense9"], 5),
            "no_tri_gain": round(nt_both - nt_base, 5),
        },
        "best_epoch_at_last_ab": {
            **s_best_ab,
            "no_tri": nt_best_ab,
            "gain": round(s_best_ab["mAP50-95"] - s_base["mAP50-95"], 5),
            "mAP75_gain": round(s_best_ab["mAP75"] - s_base["mAP75"], 4),
        },
        "zero_ir_at_last_ab": {**s_noir, "no_tri": nt_noir, "ir_gain": round(s_both["mAP50-95"] - s_noir["mAP50-95"], 5)},
        "per_class_both": {c: round(m_both["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"], 4) for c in CLASS_NAMES},
    }
    (fold_dir / "ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [Fold {fold} Disentangled Ablation Summary] ===\n{json.dumps(report, indent=2)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return report


def run_end_to_end_dry_run(run_root: Path, backbone_name: str = "convnext_small", arch_ver: str = "v1") -> None:
    """Mandatory end-to-end verification: crop/mask geometry, hflip symmetry, loss edge cases, GPU VRAM, TTA, and zip export."""
    print(f"=== [STAGE 0 DRY-RUN arch={arch_ver}] End-to-end verification (geometry, edge cases, GPU bf16, TTA, zip) ===", flush=True)
    t0 = monotonic()

    # 1. Exact fractional-center crop & hflip geometric alignment check (C1 verification)
    rng_np = np.random.default_rng(42)
    dummy_rgb = rng_np.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
    dummy_ir = rng_np.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
    box = np.array([100.3, 200.7, 133.9, 240.2], dtype=np.float32)  # fractional center!
    gt = np.array([104.1, 203.2, 132.5, 237.8], dtype=np.float32)
    crop, geom, axis_x, box_c = extract_7ch_roi_crop(dummy_rgb, dummy_ir, box)
    assert crop.shape == (7, CROP_SIZE, CROP_SIZE) and geom.shape == (GEOM_DIM,)

    # Verify flipping the crop matches the mirrored box inside the exact same crop window [ix0, ix0 + s_int)
    x1, y1, x2, y2, ix0, iy0, s_int = crop_square_bounds(box, (1080, 1920))
    scale = float(CROP_SIZE) / float(s_int)
    box_mir = mirror_box_x(box_c, axis_x)
    gt_mir = mirror_box_x(gt, axis_x)
    mx1_m = int(np.clip(round((box_mir[0] - ix0) * scale), 0, CROP_SIZE - 1))
    mx2_m = int(np.clip(round((box_mir[2] - ix0) * scale), mx1_m + 1, CROP_SIZE))
    my1_m = int(np.clip(round((y1 - iy0) * scale), 0, CROP_SIZE - 1))
    my2_m = int(np.clip(round((y2 - iy0) * scale), my1_m + 1, CROP_SIZE))
    expected_mask_mir = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    expected_mask_mir[my1_m:my2_m, mx1_m:mx2_m] = 1.0
    assert np.array_equal(crop[6, :, ::-1], expected_mask_mir), "HFlip mask pixel mismatch on fractional center!"
    d = compute_box_delta(box_c, gt)
    d_mir = compute_box_delta(box_mir, gt_mir)
    assert np.allclose(flip_delta_x(d), d_mir, atol=1e-5), f"HFlip delta mismatch: {flip_delta_x(d)} vs {d_mir}"
    restored = apply_box_delta_np(box_c[None, :], d[None, :], (1080, 1920), beta=1.0)[0]
    assert np.allclose(restored, gt, atol=1e-4)

    # Verify small box (>=12px) is NEVER shrunk below 12px by apply_box_delta_np (C4 verification)
    tiny_box = np.array([[100.0, 100.0, 113.0, 110.0]], dtype=np.float32)  # max_side=13
    shrink_d = np.array([[0.35, 0.35, -0.35, -0.35]], dtype=np.float32)
    kept_tiny = apply_box_delta_np(tiny_box, shrink_d, (1080, 1920), beta=1.0, preserve_min_max_side=12.0)
    assert float(max(kept_tiny[0, 2] - kept_tiny[0, 0], kept_tiny[0, 3] - kept_tiny[0, 1])) >= 12.0

    # 2. Model build, decoupled stem zero-init check, GPU bf16 train peak (img_batch=2 -> 152 crops), edge cases
    model = CascadeROIVisualRefiner(backbone_name=backbone_name, arch_ver=arch_ver, pretrained=True, num_classes=12).cuda()
    assert float(model.features[0][0].aux_conv.weight.detach().abs().max()) == 0.0, "IR+Mask aux_conv not zero-init!"
    assert float(model.box_head[-1].weight.detach().abs().max()) == 0.0, "box_head not zero-init!"

    for edge_name, real_frac, box_frac in (("normal_peak", 0.8, 0.5), ("zero_real", 0.0, 0.5), ("zero_pos_box", 0.8, 0.0)):
        bs = 152 if edge_name == "normal_peak" else 32
        torch.cuda.reset_peak_memory_stats()
        crops_t = torch.randn(bs, 7, CROP_SIZE, CROP_SIZE, device="cuda")
        geoms_t = torch.randn(bs, GEOM_DIM, device="cuda")
        cls_t = torch.randint(0, 12, (bs,), device="cuda")
        pri_t = torch.randn(bs, PRIOR_DIM, device="cuda")
        fake_batch = {
            "crops": crops_t,
            "geoms": geoms_t,
            "cls_ids": cls_t,
            "priors": pri_t,
            "is_real": (torch.arange(bs, device="cuda") < int(bs * real_frac)).float(),
            "y_coco_q": torch.rand(bs, device="cuda"),
            "y_vis_iou": torch.rand(bs, device="cuda"),
            "box_mask": (torch.arange(bs, device="cuda") < int(bs * box_frac)).float(),
            "prop_boxes": torch.tensor([[100.0, 100.0, 200.0, 200.0]], device="cuda").repeat(bs, 1),
            "gt_boxes": torch.tensor([[105.0, 102.0, 198.0, 205.0]], device="cuda").repeat(bs, 1),
            "delta_tgt": torch.zeros(bs, 4, device="cuda"),
        }
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(crops_t, geoms_t, cls_t, pri_t)
            loss, st = compute_refiner_loss(out, fake_batch)
        assert torch.isfinite(loss), f"Non-finite loss in {edge_name}: {st}"
        loss.backward()
        if edge_name == "normal_peak":
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            g_rgb = float(model.features[0][0].rgb_conv.weight.grad.abs().sum())
            g_ir = float(model.features[0][0].aux_conv.weight.grad[:, :3].abs().sum())
            g_msk = float(model.features[0][0].aux_conv.weight.grad[:, 3:4].abs().sum())
            g_box = float(model.box_head[-1].weight.grad.abs().sum())
            assert g_rgb > 0 and g_ir > 0 and g_msk > 0 and g_box > 0
            print(
                f"  [DRY-RUN TRAIN PEAK OK] bs={bs} | peak_VRAM={vram_gb:.2f} GB | loss={st} | "
                f"grads(rgb={g_rgb:.2e}, ir={g_ir:.2e}, mask={g_msk:.2e}, box={g_box:.2e})",
                flush=True,
            )

    # 3. Checkpoint bf16 save -> weights_only=True reload round-trip check
    run_root.mkdir(parents=True, exist_ok=True)
    tmp_ck = run_root / "_dry_run_ckpt.pt"
    bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    torch.save(
        {
            "epoch": 1,
            "backbone": backbone_name,
            "arch_ver": arch_ver,
            "top_k": 60,
            "prior_mean": torch.zeros(PRIOR_DIM),
            "prior_std": torch.ones(PRIOR_DIM),
            "model_state_dict": bf16_sd,
        },
        tmp_ck,
    )
    reloaded = _load_ckpt_weights_fp32(tmp_ck)
    model.load_state_dict(reloaded["model_state_dict"], strict=True)
    tmp_ck.unlink(missing_ok=True)

    # 4. End-to-end dataset(train=True) invariant + predict_records(chunk=1, workers=2, TTA) + non-zero delta blend + zip
    vis_dir = ROOT / "data/Train2000/visible"
    sample_imgs = (sorted(vis_dir.glob("*.png")) + sorted(vis_dir.glob("*.jpg")))[:2]
    assert len(sample_imgs) >= 2, f"Expected >=2 images in {vis_dir} for end-to-end dry-run"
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
                "y_coco_q": np.full((len(pr),), 0.7, dtype=np.float32),
                "max_iou": np.full((len(pr),), 0.8, dtype=np.float32),
                "best_gt": gt_a[: len(pr)],
                "gt": gt_a,
                "gt_cls": gt_c,
            }
        )
    ds_tr = ImageGroupedROIDataset(fake_recs, np.zeros(PRIOR_DIM, np.float32), np.ones(PRIOR_DIM, np.float32), top_k=60, tight_gt_prob=0.25, train=True)
    ds_tr.set_epoch(1)
    item0 = ds_tr[0]
    for j in range(len(item0["prop_boxes"])):
        if float(item0["box_mask"][j]) > 0.5:
            d_chk = compute_box_delta(item0["prop_boxes"][j].numpy(), item0["gt_boxes"][j].numpy())
            assert np.allclose(item0["delta_tgt"][j].numpy(), d_chk, atol=1e-5), "Dataset train delta invariant failed!"

    outs = predict_records(
        model,
        fake_recs,
        prior_mean=np.zeros(PRIOR_DIM, np.float32),
        prior_std=np.ones(PRIOR_DIM, np.float32),
        top_k=60,
        img_batch=2,
        max_crop_batch=1,
        workers=2,
        use_hflip_tta=True,
    )
    if len(outs[0]["delta"]):
        outs[0]["delta"][:] = np.array([0.05, -0.04, -0.03, 0.06], dtype=np.float32)
    blended = blend_refined_predictions(fake_recs, outs, alpha=0.35, beta=0.50)
    dry_zip_dir = run_root / "_dry_run_zip"
    zrep = write_submission_zip(fake_recs, blended, dry_zip_dir, expected_count=len(fake_recs))
    (dry_zip_dir / "results.zip").unlink(missing_ok=True)
    dry_zip_dir.rmdir()
    print(f"  [DRY-RUN CKPT + TRAIN_DS + TTA(chunk=1,w=2) + ZIP OK] imgs={len(fake_recs)} | empty={zrep['empty_files']} | boxes={zrep['boxes']}", flush=True)

    print(f"=== [DRY-RUN PASSED] in {monotonic()-t0:.1f}s ===", flush=True)
    del model
    torch.cuda.empty_cache()


def eval_cv5_and_export(
    run_root: Path,
    oof_props: dict[int, list[dict]],
    test_props: list[dict],
    export_dir: Path | None,
    backbone_name: str = "convnext_small",
    ckpt_kind: str = "last",
    top_k: int = 60,
    eval_img_batch: int = 4,
    max_crop_batch: int = 192,
    workers: int = 4,
) -> None:
    """Evaluate 2,000-img OOF with fold-nested (alpha, beta) + single-config mode verification, and export Test1000."""
    val_outs = {}
    for k in range(5):
        p = run_root / f"f{k}/val_roi_preds_{ckpt_kind}.pkl"
        assert p.is_file(), f"Missing fold {k} val predictions: {p}"
        with open(p, "rb") as f:
            blob = pickle.load(f)
        assert blob["stems"] == [r["stem"] for r in oof_props[k]], f"Stem mismatch in {p}"
        outs_k = blob["outs"]
        assert len(outs_k) == len(oof_props[k])
        for ro, rec in zip(outs_k, oof_props[k]):
            assert len(ro["delta"]) == min(top_k, len(rec["preds"])), f"top_k mismatch in {p}"
        val_outs[k] = outs_k

    # Baseline 2,000-img OOF
    all_oof_recs = [r for k in range(5) for r in oof_props[k]]
    zero_per_fold = {
        k: [{"delta": np.zeros((0, 4), np.float32), "p_tp": np.zeros((0,), np.float32), "p_q": np.zeros((0,), np.float32)} for _ in oof_props[k]]
        for k in range(5)
    }
    zero_all = [z for k in range(5) for z in zero_per_fold[k]]
    _, s_base, nt_base = eval_refiner_on_records(all_oof_recs, zero_all, alpha=0.0, beta=0.0)
    pf_base = {k: eval_refiner_on_records(oof_props[k], zero_per_fold[k], alpha=0.0, beta=0.0)[1]["mAP50-95"] for k in range(5)}
    print(f"\n=== [CV5 OOF Baseline] {s_base} | no_tri={nt_base:.5f} | folds={pf_base} ===", flush=True)

    # Outer-fold selection of (alpha, beta) over calibrated small-step range
    grid = [(a, b) for a in (0.0, 0.05, 0.10, 0.15, 0.20) for b in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)]
    nested_ev_all = []
    pf_nested = {}
    chosen_ab = []
    for k_val in range(5):
        tr_recs = [r for k in range(5) if k != k_val for r in oof_props[k]]
        tr_outs = [o for k in range(5) if k != k_val for o in val_outs[k]]
        best_ab, best_tr_m = (0.0, 0.0), -1.0
        for a, b in grid:
            _, st, _ = eval_refiner_on_records(tr_recs, tr_outs, alpha=a, beta=b)
            if st["mAP50-95"] > best_tr_m:
                best_tr_m = st["mAP50-95"]
                best_ab = (a, b)
        chosen_ab.append(best_ab)
        preds_k = blend_refined_predictions(oof_props[k_val], val_outs[k_val], alpha=best_ab[0], beta=best_ab[1])
        ev_k = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": p, "sub": r["sub"]} for r, p in zip(oof_props[k_val], preds_k)]
        pf_nested[k_val] = round(compute_metrics(ev_k)["mAP50-95"], 5)
        nested_ev_all.extend(ev_k)

    m_nest = compute_metrics(nested_ev_all)
    s_nest = summarize(m_nest)
    nt_nest = round(float(np.mean([m_nest["per_class"].get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"])), 5)
    wins = sum(1 for k in range(5) if pf_nested[k] > pf_base[k])

    # Select single export (alpha, beta) strictly from the actual chosen pairs (mode, tie-broken by full-OOF)
    ab_counts = Counter(chosen_ab)
    max_freq = max(ab_counts.values())
    top_pairs = [ab for ab, cnt in ab_counts.items() if cnt == max_freq]
    all_val_outs = [o for k in range(5) for o in val_outs[k]]
    best_single = max(
        ((ab, *eval_refiner_on_records(all_oof_recs, all_val_outs, alpha=ab[0], beta=ab[1])) for ab in top_pairs),
        key=lambda x: x[2]["mAP50-95"],
    )
    (alpha_final, beta_final), _, s_single, nt_single = best_single

    print(
        f"=== [CV5 OOF Refined ({ckpt_kind})] nested={s_nest} (diff={s_nest['mAP50-95']-s_base['mAP50-95']:+.5f}, "
        f"m75={s_nest['mAP75']-s_base['mAP75']:+.4f}, nt={nt_nest:.5f} {nt_nest-nt_base:+.5f}, wins={wins}/5) | "
        f"export_ab=({alpha_final:.2f},{beta_final:.2f}) single_oof={s_single} (nt={nt_single:.5f}) | chosen={chosen_ab} ===",
        flush=True,
    )

    if export_dir is None:
        return

    print(f"\n=== Exporting Test1000 5-Fold Cascade ROI Visual Refiner ({ckpt_kind}) -> {export_dir} ===", flush=True)
    t0 = monotonic()
    fold_test_outs = []
    for k in range(5):
        ck = _load_ckpt_weights_fp32(run_root / f"weights/f{k}_{ckpt_kind}.pt")
        assert int(ck.get("top_k", top_k)) == top_k, f"Checkpoint top_k mismatch for fold {k}: {ck.get('top_k')} vs {top_k}"
        model = CascadeROIVisualRefiner(
            backbone_name=ck.get("backbone", backbone_name),
            arch_ver=ck.get("arch_ver", "v1"),
            pretrained=False,
            num_classes=len(CLASS_NAMES),
        ).cuda()
        model.load_state_dict(ck["model_state_dict"], strict=True)
        outs_k = predict_records(
            model,
            test_props,
            prior_mean=ck["prior_mean"].numpy(),
            prior_std=ck["prior_std"].numpy(),
            top_k=top_k,
            img_batch=eval_img_batch,
            max_crop_batch=max_crop_batch,
            workers=workers,
            use_hflip_tta=True,
        )
        fold_test_outs.append(outs_k)
        del model
        torch.cuda.empty_cache()
        print(f"  Inferred Test1000 fold {k} ({monotonic()-t0:.1f}s)", flush=True)

    avg_test_outs = []
    for idx in range(len(test_props)):
        avg_test_outs.append(
            {
                "delta": np.mean([fold_test_outs[k][idx]["delta"] for k in range(5)], axis=0).astype(np.float32),
                "p_tp": np.mean([fold_test_outs[k][idx]["p_tp"] for k in range(5)], axis=0).astype(np.float32),
                "p_q": np.mean([fold_test_outs[k][idx]["p_q"] for k in range(5)], axis=0).astype(np.float32),
            }
        )

    final_preds = blend_refined_predictions(test_props, avg_test_outs, alpha=alpha_final, beta=beta_final)
    zrep = write_submission_zip(test_props, final_preds, export_dir, expected_count=1000)

    rep = {
        "candidate": export_dir.name,
        "backbone": backbone_name,
        "ckpt_kind": ckpt_kind,
        "early_stop_note": "best uses val-fold early stopping; last is fixed-epoch unbiased.",
        "alpha": alpha_final,
        "beta": beta_final,
        "chosen_ab_per_fold": chosen_ab,
        "oof_baseline": {**s_base, "no_tri": nt_base, "folds": pf_base},
        "oof_nested_perfold_ab": {**s_nest, "no_tri": nt_nest, "wins": f"{wins}/5", "folds": pf_nested},
        "oof_single_export_ab": {**s_single, "no_tri": nt_single},
        **zrep,
        "seconds": round(monotonic() - t0, 1),
    }
    (export_dir / "export.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("build_proposals", "dry_run", "train", "eval_export"), required=True)
    ap.add_argument("--run-root", type=Path, default=ROOT / "runs/1217_roi_refiner_cxs")
    ap.add_argument("--backbone", choices=("convnext_small", "convnext_base"), default="convnext_small")
    ap.add_argument("--arch", choices=("v1", "v2"), default="v1")
    ap.add_argument("--tight-gt-prob", type=float, default=-1.0, help="Fraction of jittered GTs generated as tight IoU>=0.90 identity samples (default: 0.0 for v1, 0.25 for v2).")
    ap.add_argument("--ckpt-kind", choices=("last", "best"), default="last")
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--img-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-img-batch", type=int, default=4)
    ap.add_argument("--max-crop-batch", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--collapse-score-mode", choices=("matched",), default="matched")
    ap.add_argument("--strict-dist", action="store_true")
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    torch.set_num_threads(4)
    args.run_root.mkdir(parents=True, exist_ok=True)
    if args.mode in ("train", "eval_export"):
        cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        (args.run_root / "resolved.yaml").write_text(yaml.safe_dump(cfg_dump, sort_keys=False), encoding="utf-8")

    tight_p = args.tight_gt_prob if args.tight_gt_prob >= 0.0 else (0.25 if args.arch == "v2" else 0.0)
    if args.mode == "dry_run":
        run_end_to_end_dry_run(args.run_root, backbone_name=args.backbone, arch_ver=args.arch)
        return

    need_test = args.mode in ("build_proposals", "eval_export")
    oof_p, test_p = build_proposals_cache(
        args.run_root,
        oof_caches=DEFAULT_OOF_CACHES,
        test_caches=DEFAULT_TEST_CACHES,
        family_weights=DEFAULT_FAMILY_WEIGHTS,
        use_hflip=True,
        hflip_ratio=0.85,
        wbf_iou=0.65,
        collapse_score_mode=args.collapse_score_mode,
        top_k_dist=args.top_k,
        need_test=need_test,
        strict_dist=args.strict_dist,
    )
    if args.mode == "build_proposals":
        return

    with open(oof_p, "rb") as f:
        oof_props = pickle.load(f)

    if args.mode == "train":
        for k in args.folds:
            train_one_fold(
                fold=k,
                oof_props=oof_props,
                run_root=args.run_root,
                backbone_name=args.backbone,
                arch_ver=args.arch,
                tight_gt_prob=tight_p,
                epochs=args.epochs,
                img_batch=args.img_batch,
                grad_accum=args.grad_accum,
                eval_img_batch=args.eval_img_batch,
                max_crop_batch=args.max_crop_batch,
                workers=args.workers,
                lr_backbone=args.lr_backbone,
                lr_head=args.lr_head,
                top_k=args.top_k,
                seed=args.seed,
            )
    elif args.mode == "eval_export":
        assert test_p is not None
        with open(test_p, "rb") as f:
            test_props = pickle.load(f)
        eval_cv5_and_export(
            args.run_root,
            oof_props=oof_props,
            test_props=test_props,
            export_dir=args.export_dir,
            backbone_name=args.backbone,
            ckpt_kind=args.ckpt_kind,
            top_k=args.top_k,
            eval_img_batch=args.eval_img_batch,
            max_crop_batch=args.max_crop_batch,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
