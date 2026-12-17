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

# Full 12/12 semantic mapping from Objects365-366 (0='None', 1..365=categories) to PRML-12.
OBJ365_WARM_MAP = {
    0: [1],                                      # person -> Person
    1: [22, 73],                                 # boat -> Boat, Sailboat
    2: [57, 79, 93, 97, 100, 137, 140, 241],     # animal -> Bird, Horse, Dog, Cow, Sheep, Duck, Cat, Deer
    3: [3, 25, 48],                              # seat -> Chair, Bench, Stool
    4: [90, 128, 268, 306],                      # sign -> Traffic/Stop/Speed Limit/Crosswalk Sign
    5: [47],                                     # bicycle -> Bicycle
    6: [6, 127],                                 # car -> Car, Sports Car
    7: [119, 157, 166, 178, 207, 240, 248],      # ball -> Soccer, Other Balls, Baseball, Basketball, etc.
    8: [7, 12, 41],                              # light -> Lamp, Street Lights, Traffic Light
    9: [45],                                     # garbage can -> Trash bin Can
    10: [115, 264],                              # uav -> Airplane, Helicopter
    11: [184],                                   # tricycle -> Tricycle
}

MULTI_SCALE_HW = [
    (640, 1152),
    (704, 1280),
    (768, 1376),
    (800, 1440),
]

HIGH_RES_SCALE_HW = [
    (704, 1280),
    (768, 1376),
    (832, 1472),
    (896, 1600),
]


def select_warm_map(weights_dir: Path) -> dict:
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    id2 = cfg.get("id2label", {})
    n_labels = len(id2)
    wmap = OBJ365_WARM_MAP if n_labels >= 365 else COCO_WARM_MAP
    print(f"Selected warm_map for {weights_dir.name} (n_labels={n_labels}, mapped={len(wmap)}/12):", flush=True)
    for k, vs in wmap.items():
        print(f"  cls {k:2d} ({CLASS_NAMES[k]:11s}) <- {[(v, id2.get(str(v), '?')) for v in vs]}", flush=True)
    return wmap

VALIDATOR_STUB = type("MatchSettings", (), {"iouv": torch.linspace(0.5, 0.95, 10)})()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _dedup_gt_same_class(cls: np.ndarray, xyxy: np.ndarray, iou_thr: float):
    if iou_thr <= 0.0 or len(cls) <= 1:
        return cls, xyxy
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    order = np.argsort(-areas, kind="stable")
    keep = []
    for idx in order:
        c = cls[idx]
        b = xyxy[idx]
        dup = False
        for ki in keep:
            if cls[ki] != c:
                continue
            kb = xyxy[ki]
            ix1 = max(b[0], kb[0])
            iy1 = max(b[1], kb[1])
            ix2 = min(b[2], kb[2])
            iy2 = min(b[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            union = areas[idx] + areas[ki] - inter
            if union > 0.0 and (inter / union) >= iou_thr:
                dup = True
                break
        if not dup:
            keep.append(idx)
    keep.sort()
    return cls[keep], xyxy[keep]


def load_yolo_labels(img_path: Path, label_dir: Path | None = None, dedup_iou: float = 0.0):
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
    cls_v = cls[valid]
    xyxy_v = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1)
    if dedup_iou > 0.0:
        cls_v, xyxy_v = _dedup_gt_same_class(cls_v, xyxy_v, dedup_iou)
    return cls_v, xyxy_v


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


def sync_target_zoom_crop(
    rgb,
    ir,
    depth_2ch,
    cls,
    xyxy,
    min_scale: float = 0.42,
    max_scale: float = 0.65,
    focus_classes: tuple[int, ...] = (4, 7, 8, 10, 11),
    small_area_thr: float = 0.008,
):
    """Inference-matched local zoom crop (42%..65%) anchored around weak/small targets."""
    h, w = rgb.shape[:2]
    if len(cls) == 0:
        return rgb, ir, depth_2ch, cls, xyxy
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    cls_focus_idx = np.flatnonzero(np.isin(cls, focus_classes))
    small_idx = np.flatnonzero(areas < small_area_thr)
    px = xyxy * np.array([w, h, w, h], dtype=np.float32)
    orig_area = np.maximum((px[:, 2] - px[:, 0]) * (px[:, 3] - px[:, 1]), 1.0)

    for _ in range(8):
        scale = random.uniform(min_scale, max_scale)
        ch, cw = int(round(h * scale)), int(round(w * scale))
        r = random.random()
        if len(cls_focus_idx) > 0 and r < 0.75:
            ai = int(random.choice(cls_focus_idx))
        elif len(small_idx) > 0 and r < 0.92:
            ai = int(random.choice(small_idx))
        else:
            ai = random.randrange(len(cls))
        ax1, ay1, ax2, ay2 = px[ai]
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        # Keep anchor comfortably inside crop with random offset (never always dead-center).
        margin_x = min(0.12 * cw, max(4.0, 0.5 * (ax2 - ax1)))
        margin_y = min(0.12 * ch, max(4.0, 0.5 * (ay2 - ay1)))
        lo_x = max(0, int(round(acx - cw + margin_x)))
        hi_x = min(max(0, w - cw), int(round(acx - margin_x)))
        lo_y = max(0, int(round(acy - ch + margin_y)))
        hi_y = min(max(0, h - ch), int(round(acy - margin_y)))
        x0 = random.randint(lo_x, hi_x) if lo_x <= hi_x else max(0, min(w - cw, int(round(acx - cw * 0.5))))
        y0 = random.randint(lo_y, hi_y) if lo_y <= hi_y else max(0, min(h - ch, int(round(acy - ch * 0.5))))
        x1, y1 = x0 + cw, y0 + ch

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
    return sync_random_crop(rgb, ir, depth_2ch, cls, xyxy, min_scale=0.60)


class ThreeModalCopyPasteBank:
    """Domain-pure synchronized (RGB, IR, Depth) cutout bank for starved macro-mAP classes.

    - Strictly separates .png (1080p) and .jpg (360p) cutouts so sensor domains never mix.
    - Focuses on truly starved/low-AP foreground classes:
      .png -> tricycle (11), ball (7), png-uav (10); .jpg -> uav (10).
    - Feathers only the outer context margin (keeping the object crisp at alpha=1.0),
      copies sharp binary depth masks without edge bleeding, respects vertical scene priors,
      avoids the ~12% black left/right IR borders, and rejects overlaps with existing GT.
    """

    PNG_CLASS_WEIGHTS = ((11, 0.40), (7, 0.35), (10, 0.25))
    JPG_CLASS_WEIGHTS = ((10, 1.00),)
    VERT_PRIORS = {
        10: (0.08, 0.55),  # uav: upper sky / mid-air
        11: (0.48, 0.88),  # tricycle: ground / road plane
        7: (0.25, 0.90),   # ball: ground / mid-frame
    }

    def __init__(
        self,
        items: list[tuple[Path, Path | None]],
        dedup_iou: float = 0.0,
        include_raw_int: bool = False,
        test_cp_json: Path | None = None,
        test_dir: Path = DEFAULT_TEST_DIR,
    ):
        self.png_bank: dict[int, list[dict]] = {11: [], 7: [], 10: []}
        self.jpg_bank: dict[int, list[dict]] = {10: []}
        seen: set[Path] = set()
        for p, label_dir in items:
            if p in seen:
                continue
            seen.add(p)
            is_jpg = p.suffix.lower() == ".jpg"
            if is_jpg:
                continue  # Copy-Paste is applied exclusively to .png domain.
            target_cls = set(self.png_bank.keys())
            cls, xyxy = load_yolo_labels(p, label_dir=label_dir, dedup_iou=dedup_iou)
            if len(cls) == 0 or not any(int(c) in target_cls for c in cls):
                continue
            rgb, ir, depth_ch = read_three_modal_arrays(p, include_raw_int=include_raw_int)
            self._harvest_from_triplet(rgb, ir, depth_ch, cls, xyxy, target_cls, min_px=10.0)

        if test_cp_json is not None and test_cp_json.is_file():
            recs = json.loads(test_cp_json.read_text(encoding="utf-8"))
            by_img: dict[str, list[dict]] = {}
            for r in recs:
                by_img.setdefault(r["img"], []).append(r)
            added = 0
            for fn, rs in by_img.items():
                p = test_dir / fn
                if not p.is_file():
                    continue
                rgb, ir, depth_ch = read_three_modal_arrays(p, include_raw_int=include_raw_int)
                cls = np.asarray([int(r["cls"]) for r in rs], dtype=np.int64)
                xyxy = np.asarray([r.get("xyxy", r.get("xyxy_norm")) for r in rs], dtype=np.float32)
                added += self._harvest_from_triplet(rgb, ir, depth_ch, cls, xyxy, set(self.png_bank.keys()), min_px=10.0)
            print(f"Harvested {added} verified Test1000 .png rare cutouts from {test_cp_json}", flush=True)

    def _harvest_from_triplet(self, rgb, ir, depth_ch, cls, xyxy, target_cls, min_px: float = 10.0) -> int:
        h, w = rgb.shape[:2]
        n_add = 0
        for c, b in zip(cls, xyxy):
            ci = int(c)
            if ci not in target_cls:
                continue
            if b[0] < 0.008 or b[1] < 0.008 or b[2] > 0.992 or b[3] > 0.992:
                continue
            bx1 = int(round(float(b[0]) * w))
            by1 = int(round(float(b[1]) * h))
            bx2 = int(round(float(b[2]) * w))
            by2 = int(round(float(b[3]) * h))
            bw, bh = bx2 - bx1, by2 - by1
            if bw < min_px or bh < min_px:
                continue
            pad = max(3, min(14, int(round(0.08 * min(bw, bh)))))
            px1 = max(0, bx1 - pad)
            py1 = max(0, by1 - pad)
            px2 = min(w, bx2 + pad)
            py2 = min(h, by2 + pad)
            entry = {
                "cls": ci,
                "rgb": np.ascontiguousarray(rgb[py1:py2, px1:px2]),
                "ir": np.ascontiguousarray(ir[py1:py2, px1:px2]),
                "depth": np.ascontiguousarray(depth_ch[py1:py2, px1:px2]),
                "inner": (bx1 - px1, by1 - py1, bx2 - px1, by2 - py1),
            }
            self.png_bank[ci].append(entry)
            n_add += 1
        return n_add

    def summary(self) -> str:
        png_s = ", ".join(f"{CLASS_NAMES[c]}={len(v)}" for c, v in self.png_bank.items())
        jpg_s = ", ".join(f"{CLASS_NAMES[c]}={len(v)}" for c, v in self.jpg_bank.items())
        return f"CopyPasteBank(png: {png_s} | jpg: {jpg_s})"

    @staticmethod
    def _make_feather_alpha(
        ph: int, pw: int, ix1: int, iy1: int, ix2: int, iy2: int, soft_corners: bool = False
    ) -> np.ndarray:
        """1.0 inside the tight object box, smoothly ramping to 0.0 across outer pad margin.

        For compact objects like ball/uav (soft_corners=True), also gently round the 4 outer corners
        beyond normalized radius 0.85 so rectangular background corners never form hard sticker edges.
        """
        ax = np.ones(pw, dtype=np.float32)
        ay = np.ones(ph, dtype=np.float32)
        if ix1 > 0:
            ax[:ix1] = np.linspace(0.0, 1.0, ix1, endpoint=False, dtype=np.float32)
        if ix2 < pw:
            ax[ix2:] = np.linspace(1.0, 0.0, pw - ix2, endpoint=False, dtype=np.float32)
        if iy1 > 0:
            ay[:iy1] = np.linspace(0.0, 1.0, iy1, endpoint=False, dtype=np.float32)
        if iy2 < ph:
            ay[iy2:] = np.linspace(1.0, 0.0, ph - iy2, endpoint=False, dtype=np.float32)
        alpha = (ay[:, None] * ax[None, :]).astype(np.float32)
        if soft_corners:
            cx = 0.5 * (ix1 + ix2)
            cy = 0.5 * (iy1 + iy2)
            rx = max(2.0, 0.5 * (ix2 - ix1))
            ry = max(2.0, 0.5 * (iy2 - iy1))
            yy, xx = np.ogrid[:ph, :pw]
            r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2).astype(np.float32)
            # 1.0 inside r <= 0.85, linear ramp to 0.0 by r = 1.25 (preserves full ball/drone + rotors).
            radial = np.clip((1.25 - r) / 0.40, 0.0, 1.0).astype(np.float32)
            alpha = alpha * radial
        return alpha

    def _sample_entry(self, is_jpg: bool):
        bank = self.jpg_bank if is_jpg else self.png_bank
        weights = self.JPG_CLASS_WEIGHTS if is_jpg else self.PNG_CLASS_WEIGHTS
        avail = [(c, wt) for c, wt in weights if len(bank.get(c, ())) > 0]
        if not avail:
            return None
        total = sum(wt for _, wt in avail)
        r = random.uniform(0.0, total)
        acc = 0.0
        chosen = avail[-1][0]
        for c, wt in avail:
            acc += wt
            if r <= acc:
                chosen = c
                break
        return random.choice(bank[chosen])

    def apply(self, is_jpg: bool, rgb: np.ndarray, ir: np.ndarray, depth_ch: np.ndarray, cls: np.ndarray, xyxy: np.ndarray):
        h, w = rgb.shape[:2]
        n_paste = 1 if is_jpg else random.choice((1, 2))
        cur_cls = list(cls.tolist())
        cur_boxes = [b.copy() for b in xyxy]
        copied = False

        for _ in range(n_paste):
            entry = self._sample_entry(is_jpg)
            if entry is None:
                break
            p_rgb = entry["rgb"]
            p_ir = entry["ir"]
            p_d = entry["depth"]
            ix1, iy1, ix2, iy2 = entry["inner"]
            ph0, pw0 = p_rgb.shape[:2]

            scale = random.uniform(0.85, 1.15)
            max_scale = min((0.70 * w) / max(1, pw0), (0.70 * h) / max(1, ph0))
            scale = min(scale, max_scale)
            pw = max(6, int(round(pw0 * scale)))
            ph = max(6, int(round(ph0 * scale)))
            if pw >= w - 4 or ph >= h - 4:
                continue

            sx = pw / float(pw0)
            sy = ph / float(ph0)
            ix1_s = int(round(ix1 * sx))
            iy1_s = int(round(iy1 * sy))
            ix2_s = max(ix1_s + 2, min(pw, int(round(ix2 * sx))))
            iy2_s = max(iy1_s + 2, min(ph, int(round(iy2 * sy))))

            p_rgb_s = cv2.resize(p_rgb, (pw, ph), interpolation=cv2.INTER_LINEAR)
            p_ir_s = cv2.resize(p_ir, (pw, ph), interpolation=cv2.INTER_LINEAR)
            m_s = cv2.resize(p_d[:, :, 0], (pw, ph), interpolation=cv2.INTER_NEAREST)
            d_s = cv2.resize(p_d[:, :, 1], (pw, ph), interpolation=cv2.INTER_LINEAR) * (m_s > 0.5)
            if p_d.shape[2] >= 3:
                di_s = cv2.resize(p_d[:, :, 2], (pw, ph), interpolation=cv2.INTER_NEAREST) * (m_s > 0.5)
                p_d_s = np.stack([m_s, d_s, di_s], axis=-1).astype(np.float32)
            else:
                p_d_s = np.stack([m_s, d_s], axis=-1).astype(np.float32)

            if random.random() < 0.50:
                p_rgb_s = np.ascontiguousarray(p_rgb_s[:, ::-1])
                p_ir_s = np.ascontiguousarray(p_ir_s[:, ::-1])
                p_d_s = np.ascontiguousarray(p_d_s[:, ::-1])
                ix1_s, ix2_s = pw - ix2_s, pw - ix1_s

            vy_lo, vy_hi = self.VERT_PRIORS.get(entry["cls"], (0.20, 0.85))
            # Avoid ~12% black left/right IR borders on both .png and .jpg.
            x_min = max(0, int(round(0.13 * w)) - pw // 2)
            x_max = min(w - pw, int(round(0.87 * w)) - pw // 2)
            y_min = max(0, int(round(vy_lo * h)) - ph // 2)
            y_max = min(h - ph, int(round(vy_hi * h)) - ph // 2)
            if x_min > x_max:
                x_min, x_max = 0, w - pw
            if y_min > y_max:
                y_min, y_max = 0, h - ph

            placed = False
            for _ in range(20):
                px0 = random.randint(x_min, x_max)
                py0 = random.randint(y_min, y_max)
                nb = np.array(
                    [(px0 + ix1_s) / w, (py0 + iy1_s) / h, (px0 + ix2_s) / w, (py0 + iy2_s) / h],
                    dtype=np.float32,
                )
                na = float((nb[2] - nb[0]) * (nb[3] - nb[1]))
                if na <= 1e-6:
                    continue
                overlap = False
                for eb in cur_boxes:
                    xx1 = max(float(nb[0]), float(eb[0]))
                    yy1 = max(float(nb[1]), float(eb[1]))
                    xx2 = min(float(nb[2]), float(eb[2]))
                    yy2 = min(float(nb[3]), float(eb[3]))
                    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                    if inter <= 0.0:
                        continue
                    ea = float((eb[2] - eb[0]) * (eb[3] - eb[1]))
                    union = na + ea - inter
                    if (union > 0.0 and inter / union > 0.05) or (inter / max(1e-6, min(na, ea)) > 0.15):
                        overlap = True
                        break
                if not overlap:
                    if not copied:
                        rgb = rgb.copy()
                        ir = ir.copy()
                        depth_ch = depth_ch.copy()
                        copied = True
                    alpha = self._make_feather_alpha(
                        ph, pw, ix1_s, iy1_s, ix2_s, iy2_s, soft_corners=(entry["cls"] in (7, 10))
                    )
                    a3 = alpha[:, :, None]
                    rgb[py0 : py0 + ph, px0 : px0 + pw] = np.clip(
                        a3 * p_rgb_s.astype(np.float32) + (1.0 - a3) * rgb[py0 : py0 + ph, px0 : px0 + pw].astype(np.float32),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    # Do not overwrite destination IR with black perspective-warped IR dead zones from source edges.
                    ir_valid = (p_ir_s.max(axis=2, keepdims=True) > 4).astype(np.float32)
                    a3_ir = a3 * ir_valid
                    ir[py0 : py0 + ph, px0 : px0 + pw] = np.clip(
                        a3_ir * p_ir_s.astype(np.float32) + (1.0 - a3_ir) * ir[py0 : py0 + ph, px0 : px0 + pw].astype(np.float32),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    hard = alpha > 0.5
                    dst_d = depth_ch[py0 : py0 + ph, px0 : px0 + pw]
                    dst_d[hard] = p_d_s[hard]
                    cur_cls.append(entry["cls"])
                    cur_boxes.append(nb)
                    placed = True
                    break
            if not placed:
                continue

        if copied:
            cls = np.asarray(cur_cls, dtype=np.int64)
            xyxy = np.clip(np.stack(cur_boxes, axis=0), 0.0, 1.0).astype(np.float32)
        return rgb, ir, depth_ch, cls, xyxy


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


def pack_three_modal_tensor(rgb, ir, depth_ch, img_h: int, img_w: int) -> torch.Tensor:
    rgb_r = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    ir_r = cv2.resize(ir, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(depth_ch[:, :, 0], (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    dval_r = cv2.resize(depth_ch[:, :, 1], (img_w, img_h), interpolation=cv2.INTER_LINEAR) * (mask_r > 0.5)
    d_tensors = [torch.from_numpy(mask_r).float(), torch.from_numpy(dval_r).float()]
    if depth_ch.shape[2] >= 3:
        # Preserve exact integer depth bits across object boundaries using nearest-neighbor resize.
        dint_r = cv2.resize(depth_ch[:, :, 2], (img_w, img_h), interpolation=cv2.INTER_NEAREST) * (mask_r > 0.5)
        d_tensors.append(torch.from_numpy(dint_r).float())
    return torch.cat(
        [
            torch.from_numpy(rgb_r).permute(2, 0, 1).float().div_(255.0),
            torch.from_numpy(ir_r).permute(2, 0, 1).float().div_(255.0),
            torch.stack(d_tensors, dim=0),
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
        mosaic_prob: float = 0.0,
        include_raw_int: bool = False,
        dedup_gt_iou: float = 0.0,
        copypaste_bank: ThreeModalCopyPasteBank | None = None,
        copypaste_prob: float = 0.0,
        zoom_crop_prob: float = 0.0,
        zoom_crop_scale: float = 0.42,
        rgb_drop_prob: float = 0.0,
        ir_drop_prob: float = 0.10,
    ):
        self.items = items
        self.img_h = img_h
        self.img_w = img_w
        self.train = train
        self.ablation = ablation
        if mosaic_prob > 0.0 and include_raw_int:
            raise ValueError("mosaic_prob > 0 is incompatible with include_raw_int=True (2ch mosaic depth canvas).")
        self.mosaic_prob = mosaic_prob
        self.include_raw_int = include_raw_int
        self.dedup_gt_iou = dedup_gt_iou if train else 0.0
        self.copypaste_bank = copypaste_bank if train else None
        self.copypaste_prob = copypaste_prob if train else 0.0
        self.zoom_crop_prob = zoom_crop_prob if train else 0.0
        self.zoom_crop_scale = zoom_crop_scale
        self.rgb_drop_prob = rgb_drop_prob if train else 0.0
        self.ir_drop_prob = ir_drop_prob if train else 0.0
        self.min_crop_scale = 0.60
        self.p_crop = 0.70

    def __len__(self):
        return len(self.items)

    def _load_single(self, idx: int):
        p, label_dir = self.items[idx]
        rgb, ir, depth_ch = read_three_modal_arrays(p, include_raw_int=self.include_raw_int)
        cls, xyxy = load_yolo_labels(p, label_dir=label_dir, dedup_iou=self.dedup_gt_iou)
        return p, rgb, ir, depth_ch, cls, xyxy

    def _load_mosaic4(self, idx: int):
        """Synchronized 4-image three-modal Mosaic onto (img_h, img_w) canvas."""
        H, W = self.img_h, self.img_w
        yc = random.randint(int(H * 0.35), int(H * 0.65))
        xc = random.randint(int(W * 0.35), int(W * 0.65))
        quads = [
            (0, 0, xc, yc),
            (xc, 0, W, yc),
            (0, yc, xc, H),
            (xc, yc, W, H),
        ]
        indices = [idx] + [random.randint(0, len(self.items) - 1) for _ in range(3)]
        canvas_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        canvas_ir = np.zeros((H, W, 3), dtype=np.uint8)
        canvas_d = np.zeros((H, W, 2), dtype=np.float32)
        all_cls, all_xyxy = [], []
        first_p = None

        for qi, (sample_idx, (x0, y0, x1, y1)) in enumerate(zip(indices, quads)):
            p, rgb, ir, depth_2ch, cls, xyxy = self._load_single(sample_idx)
            if qi == 0:
                first_p = p
            if random.random() < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                ir = np.ascontiguousarray(ir[:, ::-1])
                depth_2ch = np.ascontiguousarray(depth_2ch[:, ::-1])
                if len(xyxy):
                    xyxy = np.stack([1.0 - xyxy[:, 2], xyxy[:, 1], 1.0 - xyxy[:, 0], xyxy[:, 3]], axis=1)

            qw, qh = x1 - x0, y1 - y0
            canvas_rgb[y0:y1, x0:x1] = cv2.resize(rgb, (qw, qh), interpolation=cv2.INTER_LINEAR)
            canvas_ir[y0:y1, x0:x1] = cv2.resize(ir, (qw, qh), interpolation=cv2.INTER_LINEAR)
            m_q = cv2.resize(depth_2ch[:, :, 0], (qw, qh), interpolation=cv2.INTER_NEAREST)
            d_q = cv2.resize(depth_2ch[:, :, 1], (qw, qh), interpolation=cv2.INTER_LINEAR) * (m_q > 0.5)
            canvas_d[y0:y1, x0:x1, 0] = m_q
            canvas_d[y0:y1, x0:x1, 1] = d_q

            if len(xyxy):
                bx1 = (x0 + xyxy[:, 0] * qw) / W
                by1 = (y0 + xyxy[:, 1] * qh) / H
                bx2 = (x0 + xyxy[:, 2] * qw) / W
                by2 = (y0 + xyxy[:, 3] * qh) / H
                keep = ((bx2 - bx1) * W >= 4.0) & ((by2 - by1) * H >= 4.0)
                if keep.any():
                    all_cls.append(cls[keep])
                    all_xyxy.append(np.stack([bx1[keep], by1[keep], bx2[keep], by2[keep]], axis=1))

        if all_cls:
            cls_cat = np.concatenate(all_cls, axis=0)
            xyxy_cat = np.clip(np.concatenate(all_xyxy, axis=0), 0.0, 1.0).astype(np.float32)
        else:
            cls_cat = np.zeros((0,), dtype=np.int64)
            xyxy_cat = np.zeros((0, 4), dtype=np.float32)
        return first_p, canvas_rgb, canvas_ir, canvas_d, cls_cat, xyxy_cat

    def __getitem__(self, idx):
        if self.train and self.mosaic_prob > 0.0 and random.random() < self.mosaic_prob:
            p, rgb, ir, depth_2ch, cls, xyxy = self._load_mosaic4(idx)
            orig_h, orig_w = self.img_h, self.img_w
            if random.random() < 0.55:
                rgb = jitter_rgb(rgb)
            if random.random() < 0.35:
                ir = jitter_ir(ir)
            tensor = torch.cat(
                [
                    torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0),
                    torch.from_numpy(ir).permute(2, 0, 1).float().div_(255.0),
                    torch.from_numpy(depth_2ch).permute(2, 0, 1).float(),
                ],
                dim=0,
            )
        else:
            p, rgb, ir, depth_2ch, cls, xyxy = self._load_single(idx)
            orig_h, orig_w = rgb.shape[:2]
            is_jpg = p.suffix.lower() == ".jpg"
            if self.train:
                if (not is_jpg) and self.copypaste_bank is not None and self.copypaste_prob > 0.0:
                    if random.random() < self.copypaste_prob:
                        rgb, ir, depth_2ch, cls, xyxy = self.copypaste_bank.apply(
                            False, rgb, ir, depth_2ch, cls, xyxy
                        )
                if random.random() < self.p_crop:
                    if (
                        (not is_jpg)
                        and self.zoom_crop_prob > 0.0
                        and random.random() < (self.zoom_crop_prob / max(1e-6, self.p_crop))
                    ):
                        rgb, ir, depth_2ch, cls, xyxy = sync_target_zoom_crop(
                            rgb, ir, depth_2ch, cls, xyxy, min_scale=self.zoom_crop_scale, max_scale=0.65
                        )
                    else:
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
            r_mod = random.random()
            if self.rgb_drop_prob > 0.0 and r_mod < self.rgb_drop_prob:
                tensor[0:3].zero_()
            elif r_mod < self.rgb_drop_prob + self.ir_drop_prob:
                tensor[3:6].zero_()
            if random.random() < 0.15:
                tensor[6:].zero_()
        else:
            if self.ablation == "ir_only":
                tensor[0:3].zero_()
                tensor[6:].zero_()
            if self.ablation in ("no_ir", "rgb_only"):
                tensor[3:6].zero_()
            if self.ablation in ("no_depth", "rgb_only"):
                tensor[6:].zero_()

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
    """Resize an 8/9-channel batch to target_hw while preserving sharp binary masks & exact integer depth."""
    if tuple(imgs.shape[-2:]) == target_hw:
        return imgs
    rgb_ir = torch.nn.functional.interpolate(imgs[:, 0:6], size=target_hw, mode="bilinear", align_corners=False)
    mask = torch.nn.functional.interpolate(imgs[:, 6:7], size=target_hw, mode="nearest")
    dval = torch.nn.functional.interpolate(imgs[:, 7:8], size=target_hw, mode="bilinear", align_corners=False) * (mask > 0.5)
    parts = [rgb_ir, mask, dval]
    if imgs.shape[1] >= 9:
        dint = torch.nn.functional.interpolate(imgs[:, 8:9], size=target_hw, mode="nearest") * (mask > 0.5)
        parts.append(dint)
    return torch.cat(parts, dim=1)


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


def _wbf_two_views_bipartite(p1: np.ndarray, p2: np.ndarray, iou_thr: float = 0.60, max_det: int = 100) -> np.ndarray:
    """1-to-1 cross-view Weighted Boxes Fusion between orig (p1) and hflip (p2).

    Matches each box in p1 with at most one same-class box in p2 (never merging two distinct objects
    from the same view, preserving crowded chairs/people/animals). Matched pairs average coordinates
    weighted by confidence and average scores; unmatched single-view detections get 0.5x score.
    """
    if len(p1) == 0 and len(p2) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    if len(p1) == 0:
        out = p2.copy()
        out[:, 4] *= 0.5
        return out[np.argsort(-out[:, 4], kind="stable")[:max_det]]
    if len(p2) == 0:
        out = p1.copy()
        out[:, 4] *= 0.5
        return out[np.argsort(-out[:, 4], kind="stable")[:max_det]]

    iou = _overlap(p1, p2)
    same = p1[:, 5, None] == p2[None, :, 5]
    cands = np.argwhere(same & (iou >= iou_thr))
    fused = []
    used1, used2 = set(), set()
    if len(cands):
        # Prioritize high-confidence, high-IoU correspondences.
        pair_priority = (p1[cands[:, 0], 4] + p2[cands[:, 1], 4]) * iou[cands[:, 0], cands[:, 1]]
        for i1, i2 in cands[np.argsort(-pair_priority, kind="stable")]:
            i1, i2 = int(i1), int(i2)
            if i1 in used1 or i2 in used2:
                continue
            used1.add(i1)
            used2.add(i2)
            s1, s2 = float(p1[i1, 4]), float(p2[i2, 4])
            ws = max(1e-8, s1 + s2)
            box = (s1 * p1[i1, :4] + s2 * p2[i2, :4]) / ws
            fused.append([box[0], box[1], box[2], box[3], 0.5 * (s1 + s2), float(p1[i1, 5])])
    for i1 in range(len(p1)):
        if i1 not in used1:
            row = p1[i1].copy()
            row[4] *= 0.5
            fused.append(row.tolist())
    for i2 in range(len(p2)):
        if i2 not in used2:
            row = p2[i2].copy()
            row[4] *= 0.5
            fused.append(row.tolist())
    arr = np.asarray(fused, dtype=np.float32)
    return arr[np.argsort(-arr[:, 4], kind="stable")[:max_det]]


@torch.no_grad()
def predict_batch_hflip_wbf(
    model,
    tensors: list[torch.Tensor],
    orig_shapes: list[tuple[int, int]],
    max_det: int = 100,
    conf_thr: float = 0.001,
    iou_thr: float = 0.60,
):
    cand_k = max(max_det, 150)
    p1_list = predict_batch(model, tensors, orig_shapes, max_det=cand_k, conf_thr=conf_thr)
    flip_tensors = [torch.flip(t, dims=[-1]) for t in tensors]
    p2_list = predict_batch(model, flip_tensors, orig_shapes, max_det=cand_k, conf_thr=conf_thr)
    fused_list = []
    for p1, p2, (_, orig_w) in zip(p1_list, p2_list, orig_shapes):
        if len(p2):
            p2 = p2.copy()
            nx1 = np.clip(float(orig_w) - p2[:, 2], 0.0, float(orig_w))
            nx2 = np.clip(float(orig_w) - p2[:, 0], 0.0, float(orig_w))
            p2[:, 0] = nx1
            p2[:, 2] = nx2
        fused_list.append(_wbf_two_views_bipartite(p1, p2, iou_thr=iou_thr, max_det=max_det))
    return fused_list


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
    if args.full_data and args.val_list is not None:
        base_paths = list(dict.fromkeys(base_paths + _read_list(args.val_list)))
    items: list[tuple[Path, Path | None]] = []
    jpg_extra = max(0, int(round(args.jpg_weight)) - 1)
    base_label_dir = getattr(args, "label_dir", None)
    rfs_added = Counter()
    for p in base_paths:
        items.append((p, base_label_dir))
        is_jpg = p.suffix.lower() == ".jpg"
        extra = jpg_extra if is_jpg else 0
        if getattr(args, "rare_rfs", False):
            cls, _ = load_yolo_labels(p, label_dir=base_label_dir)
            cls_set = set(int(c) for c in cls)
            rare_extra = 0
            if 11 in cls_set:
                rare_extra = max(rare_extra, 3)  # tricycle (21 imgs -> 4x)
            if (not is_jpg) and (10 in cls_set):
                rare_extra = max(rare_extra, 3)  # .png uav (13 imgs -> 4x)
            if 7 in cls_set:
                rare_extra = max(rare_extra, 1)  # ball (75 imgs -> 2x)
            if rare_extra > extra:
                rfs_added[rare_extra] += 1
                extra = rare_extra
        for _ in range(extra):
            items.append((p, base_label_dir))
    if getattr(args, "rare_rfs", False) and rfs_added:
        print(f"Rare RFS extras applied: {dict(rfs_added)}", flush=True)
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

    warm_map = select_warm_map(args.weights)
    model = build_multimodal_dfine(
        args.weights, num_labels=len(CLASS_NAMES), warm_map=warm_map, arch=args.arch, grad_ckpt=args.grad_ckpt
    ).cuda()
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    ir_params_cnt = sum(
        p.numel() for n, p in model.named_parameters() if any(k in n for k in ("ir_encoder", "ir_embedder", "ir_stage1", "ir_stage2", "ir_stage3"))
    ) / 1e6
    new_params_cnt = sum(
        p.numel() for n, p in model.named_parameters() if any(k in n for k in ("aux_encoder", "fusions", "depth_stem", "depth_s3", ".fusion.", ".fusion_s3."))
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
        "rare_rfs": args.rare_rfs,
        "dedup_gt_iou": args.dedup_gt_iou,
        "label_dir": str(args.label_dir) if args.label_dir else None,
        "test_cp_json": str(args.test_cp_json) if args.test_cp_json else None,
        "copypaste_prob": args.copypaste_prob,
        "close_copypaste_epochs": args.close_copypaste_epochs,
        "zoom_crop_prob": args.zoom_crop_prob,
        "zoom_crop_scale": args.zoom_crop_scale,
        "multi_scale": args.multi_scale,
        "high_res": args.high_res,
        "mosaic_prob": args.mosaic_prob,
        "close_mosaic_epochs": args.close_mosaic_epochs,
        "swa_epochs": args.swa_epochs,
        "extra_list": str(args.extra_list) if args.extra_list else None,
        "extra_label_dir": str(args.extra_label_dir) if args.extra_label_dir else None,
        "img_hw": [args.img_h, args.img_w],
        "epochs": args.epochs,
        "batch_size": args.batch,
        "grad_accum": args.grad_accum,
        "grad_ckpt": args.grad_ckpt,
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

    scale_pool = HIGH_RES_SCALE_HW if args.high_res else MULTI_SCALE_HW
    # Always prepare base dataset at the largest scale when multi-scale is enabled so downsampling stays crisp.
    load_h = max(args.img_h, max(hw[0] for hw in scale_pool)) if args.multi_scale else args.img_h
    load_w = max(args.img_w, max(hw[1] for hw in scale_pool)) if args.multi_scale else args.img_w
    include_raw_int = args.arch in ("midfusion_rec", "midfusion_rec_v2")

    cp_bank = None
    if args.copypaste_prob > 0.0:
        cp_bank = ThreeModalCopyPasteBank(
            train_items,
            dedup_iou=args.dedup_gt_iou,
            include_raw_int=include_raw_int,
            test_cp_json=args.test_cp_json,
        )
        print(f"Loaded {cp_bank.summary()}", flush=True)

    train_ds = PRMLThreeModalDataset(
        train_items,
        load_h,
        load_w,
        train=True,
        mosaic_prob=args.mosaic_prob,
        include_raw_int=include_raw_int,
        dedup_gt_iou=args.dedup_gt_iou,
        copypaste_bank=cp_bank,
        copypaste_prob=args.copypaste_prob,
        zoom_crop_prob=args.zoom_crop_prob,
        zoom_crop_scale=args.zoom_crop_scale,
        rgb_drop_prob=args.rgb_drop_prob,
        ir_drop_prob=args.ir_drop_prob,
    )
    val_ds = PRMLThreeModalDataset(
        val_items, args.img_h, args.img_w, train=False, ablation="full", include_raw_int=include_raw_int
    )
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
        if any(k in name for k in ("aux_encoder", "fusions", "exchanges", "depth_stem", "depth_s3", ".fusion.", ".fusion_s3.")):
            scratch_aux_params.append(p)
        elif any(k in name for k in ("ir_encoder", "ir_embedder", "ir_stage1", "ir_stage2", "ir_stage3")):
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
    steps_per_epoch = math.ceil(len(train_loader) / float(args.grad_accum))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, steps_per_epoch)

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
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        if args.close_copypaste_epochs > 0 and epoch > args.epochs - args.close_copypaste_epochs:
            train_ds.copypaste_prob = 0.0
        else:
            train_ds.copypaste_prob = args.copypaste_prob

        if args.close_mosaic_epochs > 0 and epoch > args.epochs - args.close_mosaic_epochs:
            train_ds.mosaic_prob = 0.0
            train_ds.zoom_crop_prob = 0.0
            train_ds.min_crop_scale = 0.78
            train_ds.p_crop = 0.40
            # Smooth linear annealing across final close_mosaic_epochs window
            rem = max(0, args.epochs - epoch)
            frac = rem / float(max(1, args.close_mosaic_epochs))
            target_ir = min(args.ir_drop_prob, 0.05)
            train_ds.rgb_drop_prob = args.rgb_drop_prob * frac
            train_ds.ir_drop_prob = target_ir + (args.ir_drop_prob - target_ir) * frac
        else:
            train_ds.mosaic_prob = args.mosaic_prob
            train_ds.zoom_crop_prob = args.zoom_crop_prob
            train_ds.min_crop_scale = 0.60
            train_ds.p_crop = 0.70
            train_ds.rgb_drop_prob = args.rgb_drop_prob
            train_ds.ir_drop_prob = args.ir_drop_prob

        model.train()
        loss_sum = 0.0
        gnorm_sum = 0.0
        n_batches = 0
        n_opt_ep = 0
        optimizer.zero_grad(set_to_none=True)
        for b_idx, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.cuda(non_blocking=True)
            if args.multi_scale:
                target_hw = (args.img_h, args.img_w) if epoch > args.epochs - args.close_mosaic_epochs else random.choice(scale_pool)
                imgs = resize_batch_multimodal(imgs, target_hw)
            labels = [
                {"class_labels": t["class_labels"].cuda(non_blocking=True), "boxes": t["boxes"].cuda(non_blocking=True)}
                for t in targets
            ]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=imgs, labels=labels).loss
            (loss / float(args.grad_accum)).backward()
            loss_sum += float(loss.detach())
            n_batches += 1

            is_step = (b_idx % args.grad_accum == 0) or (b_idx == len(train_loader))
            if is_step:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                gnorm_sum += gnorm
                n_opt_ep += 1
                opt_step += 1

            if args.max_steps and opt_step >= args.max_steps:
                break

        avg_loss = loss_sum / max(1, n_batches)
        avg_gnorm = gnorm_sum / max(1, n_opt_ep)

        if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
            swa_states.append({k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()})

        if args.full_data:
            dt = monotonic() - t0
            energies = model.model.backbone.injection_energies()
            bw_str = ""
            if hasattr(model.model.backbone, "depth_stem") and hasattr(model.model.backbone.depth_stem, "last_bit_weights"):
                bw_str = f" | bitW={model.model.backbone.depth_stem.last_bit_weights}"
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, round(avg_loss, 4), round(avg_gnorm, 2), "", "", "", "", "", "", "", energies[0], energies[1], energies[2], round(dt, 1)])
            print(f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} gn={avg_gnorm:.1f} | auxE={energies}{bw_str} | {dt:.1f}s", flush=True)
            last_bf16 = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema.ema.state_dict().items()}
            tmp_last = run_dir / "weights/last.pt.tmp"
            torch.save({"epoch": epoch, "arch": args.arch, "model_state_dict": last_bf16}, tmp_last)
            tmp_last.replace(run_dir / "weights/last.pt")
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

        if args.max_steps and opt_step >= args.max_steps:
            break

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
        ab_modes = ("full", "rgb_only", "ir_only") if args.arch in ("rgbir_dual", "rgbir_dual_v2", "rgbir_cross_v3") else ("full", "no_ir", "no_depth", "rgb_only")
        for mode in ab_modes:
            ab_ds = PRMLThreeModalDataset(
                val_items, args.img_h, args.img_w, train=False, ablation=mode, include_raw_int=include_raw_int
            )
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


def apply_export_postproc(pred: np.ndarray, min_side: float = 0.0, nms_iou: float = 1.0, max_det: int = 100) -> np.ndarray:
    if len(pred) == 0:
        return pred
    out = pred
    if min_side > 0.0:
        mx = np.maximum(out[:, 2] - out[:, 0], out[:, 3] - out[:, 1])
        out = out[mx >= min_side]
    if nms_iou < 1.0 and len(out) > 1:
        order = np.argsort(-out[:, 4], kind="stable")
        out = out[order]
        keep_idx = []
        suppressed = np.zeros(len(out), dtype=bool)
        iou_m = _overlap(out, out)
        for i in range(len(out)):
            if suppressed[i]:
                continue
            keep_idx.append(i)
            suppressed |= (out[:, 5] == out[i, 5]) & (iou_m[i] >= nms_iou)
        out = out[keep_idx]
    return out[:max_det]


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
    include_raw_int = arch in ("midfusion_rec", "midfusion_rec_v2")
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
        infer_fn = predict_batch_hflip_wbf if args.hflip_wbf else predict_batch
        for start in range(0, len(all_images), batch_size):
            chunk = all_images[start : start + batch_size]
            triplets = [read_three_modal_arrays(p, include_raw_int=include_raw_int) for p in chunk]
            shapes = [t[0].shape[:2] for t in triplets]
            base_preds = infer_fn(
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
                    tpreds = infer_fn(model, crops_t, crops_sh, max_det=args.max_det, conf_thr=args.conf)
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
                if getattr(args, "min_side", 0.0) > 0.0 or getattr(args, "nms_iou", 1.0) < 1.0:
                    pred = apply_export_postproc(pred, min_side=float(args.min_side), nms_iou=float(args.nms_iou), max_det=args.max_det)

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
        "options": {"img_hw": [args.img_h, args.img_w], "batch": batch_size, "conf": args.conf, "max_det": args.max_det, "hflip_wbf": args.hflip_wbf},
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
    p_train.add_argument("--arch", choices=("zeroconv", "midfusion", "midfusion_clean", "midfusion_ms", "midfusion_rec", "midfusion_rec_v2", "rgbir_dual", "rgbir_dual_v2", "rgbir_cross_v3"), default="midfusion")
    p_train.add_argument("--rgb-drop-prob", type=float, default=0.0, help="Anti-laziness RGB modality dropout prob (mutually exclusive with IR drop).")
    p_train.add_argument("--ir-drop-prob", type=float, default=0.10, help="IR modality dropout prob.")
    p_train.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p_train.add_argument("--train-list", type=Path, default=DEFAULT_TRAIN_LIST)
    p_train.add_argument("--val-list", type=Path, default=DEFAULT_VAL_LIST)
    p_train.add_argument("--label-dir", type=Path, help="Optional derived label directory (e.g. cleaned Train2000 variant).")
    p_train.add_argument("--test-cp-json", type=Path, help="Optional JSON manifest of verified Test1000 rare cutouts for Copy-Paste.")
    p_train.add_argument("--full-data", action="store_true", help="Train on all 2,000 Train2000 images.")
    p_train.add_argument("--jpg-weight", type=float, default=1.0, help="Repeat factor for .jpg domain samples.")
    p_train.add_argument("--rare-rfs", action="store_true", help="Enable targeted RFS repeats for tricycle/png-uav/ball.")
    p_train.add_argument("--dedup-gt-iou", type=float, default=0.0, help="Deduplicate same-class GT overlaps >= IoU on load.")
    p_train.add_argument("--copypaste-prob", type=float, default=0.0, help="Probability of domain-pure 3-modal rare Copy-Paste.")
    p_train.add_argument("--close-copypaste-epochs", type=int, default=4, help="Disable Copy-Paste for the final N epochs (SWA window).")
    p_train.add_argument("--zoom-crop-prob", type=float, default=0.0, help="Probability of inference-matched target zoom crop on .png.")
    p_train.add_argument("--zoom-crop-scale", type=float, default=0.42, help="Min crop scale for target zoom crop.")
    p_train.add_argument("--multi-scale", action="store_true", help="Enable 16:9 multi-scale training.")
    p_train.add_argument("--high-res", action="store_true", help="Use high-res 16:9 multi-scale pool [704x1280..896x1600].")
    p_train.add_argument("--mosaic-prob", type=float, default=0.0, help="Probability of synchronized 4-image three-modal Mosaic.")
    p_train.add_argument("--close-mosaic-epochs", type=int, default=2, help="Disable Mosaic/zoom and fix resolution for the final N epochs.")
    p_train.add_argument("--swa-epochs", type=int, default=4, help="Average last N EMA epochs into weights/swa.pt.")
    p_train.add_argument("--extra-list", type=Path, help="Optional extra image list (e.g. pseudo-labeled Test1000).")
    p_train.add_argument("--extra-label-dir", type=Path, help="Label directory for --extra-list.")
    p_train.add_argument("--img-h", type=int, default=704)
    p_train.add_argument("--img-w", type=int, default=1280)
    p_train.add_argument("--epochs", type=int, default=18)
    p_train.add_argument("--batch", type=int, default=8)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument("--grad-ckpt", action="store_true", help="Enable backbone gradient checkpointing.")
    p_train.add_argument("--max-steps", type=int, default=0)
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
    p_exp.add_argument("--arch", choices=("zeroconv", "midfusion", "midfusion_clean", "midfusion_ms", "midfusion_rec", "midfusion_rec_v2", "rgbir_dual", "rgbir_dual_v2", "rgbir_cross_v3"))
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
    p_exp.add_argument("--hflip-wbf", action="store_true", help="Enable single-model orig+hflip 1-to-1 bipartite WBF.")
    p_exp.add_argument("--min-side", type=float, default=0.0, help="Drop predicted boxes with max(bw_px, bh_px) < min_side.")
    p_exp.add_argument("--nms-iou", type=float, default=1.0, help="Optional high-IoU same-class NMS threshold (e.g. 0.85).")

    args = parser.parse_args()
    if args.stage == "train":
        train(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
