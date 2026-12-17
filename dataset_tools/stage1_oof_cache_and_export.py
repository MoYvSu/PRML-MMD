"""Stage 1: Build reusable 2,000-image OOF prediction cache (k=200, orig+hflip+fixed local),
run strict nested-5-fold (>=4/5 folds positive) ablations for flat HFlip WBF / local / postproc,
and export Test1000 results.zip via clean flat 10-view WBF when validated.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from prml.multimodal_dfine import build_multimodal_dfine, read_three_modal_arrays
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_TEST_DIR,
    DEFAULT_WEIGHTS,
    _box_area,
    _cell_index,
    _overlap,
    _tile_rects,
    apply_export_postproc,
    compute_metrics,
    fuse_local_tiles,
    load_yolo_labels,
    pack_three_modal_tensor,
    predict_batch,
)
from train_prml_mmgdino_3modal import image_subdomain

DENSE9 = ("person", "animal", "seat", "sign", "bicycle", "car", "light", "garbage can", "uav")
RARE3 = ("boat", "ball", "tricycle")
JPG_ZERO_CLASSES = {1, 5, 7, 9, 11}  # boat, bicycle, ball, garbage can, tricycle


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_cfg_geometry(local_cfg: dict) -> list:
    return [
        int(local_cfg["grid"]),
        float(local_cfg["fw"]),
        float(local_cfg["fh"]),
        float(local_cfg["params"]["small_area"]),
    ]


LEGACY_DEFAULT_LOCAL_GEOM = [3, 0.42, 0.45, 0.008]


def wbf_weighted(
    preds_per_view: list[np.ndarray],
    weights: list[float] | None = None,
    iou_thr: float = 0.60,
    max_det: int = 200,
    score_mode: str = "total",
) -> np.ndarray:
    """Flat class-wise Weighted Boxes Fusion across N views/models (at most 1 box per view per cluster).

    score_mode:
      - "total": sum(w_i * s_i) / sum(all w_i)  (default; penalizes missing views)
      - "matched": sum(w_i * s_i) / sum(matched w_i)  (weighted mean score among matched views; no fold-dilution)
      - "max": max(s_i) among matched views
    """
    if score_mode not in ("total", "matched", "max"):
        raise ValueError(f"Unsupported wbf_weighted score_mode={score_mode!r}")
    n_views = len(preds_per_view)
    ws = [1.0] * n_views if weights is None else [float(w) for w in weights]
    w_sum = sum(ws)
    out_rows = []
    for ci in range(len(CLASS_NAMES)):
        all_b = []
        for mi, arr in enumerate(preds_per_view):
            if len(arr) == 0:
                continue
            w_m = ws[mi]
            sub = arr[arr[:, 5] == ci]
            for row in sub:
                raw_s = float(row[4])
                all_b.append((raw_s * w_m, raw_s, w_m, float(row[0]), float(row[1]), float(row[2]), float(row[3]), mi))
        if not all_b:
            continue
        all_b.sort(key=lambda x: -x[0])
        clusters: list[dict] = []
        for wsc, raw_s, w_m, x1, y1, x2, y2, mi in all_b:
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            best_ci = -1
            best_iou = iou_thr
            if clusters:
                c_boxes = np.stack([c["wbox"] for c in clusters], axis=0)
                ious = _overlap(box[None, :], c_boxes)[0]
                for idx, ov in enumerate(ious):
                    if ov >= best_iou and (mi not in clusters[idx]["models"]):
                        best_iou = float(ov)
                        best_ci = idx
            if best_ci >= 0:
                cl = clusters[best_ci]
                cl["models"].add(mi)
                cl["sum_w"] += wsc
                cl["sum_w_matched"] += w_m
                if raw_s > cl["max_sc"]:
                    cl["max_sc"] = raw_s
                cl["sum_wb"] += wsc * box
                cl["wbox"] = cl["sum_wb"] / max(1e-8, cl["sum_w"])
            else:
                clusters.append(
                    {
                        "models": {mi},
                        "sum_w": wsc,
                        "sum_w_matched": w_m,
                        "max_sc": raw_s,
                        "sum_wb": wsc * box,
                        "wbox": box.copy(),
                    }
                )
        for cl in clusters:
            wb = cl["wbox"]
            if score_mode == "total":
                sc = cl["sum_w"] / w_sum
            elif score_mode == "matched":
                sc = cl["sum_w"] / max(1e-8, cl["sum_w_matched"])
            else:
                sc = cl["max_sc"]
            out_rows.append([float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]), float(sc), float(ci)])
    if not out_rows:
        return np.zeros((0, 6), dtype=np.float32)
    arr = np.asarray(out_rows, dtype=np.float32)
    return arr[np.argsort(-arr[:, 4], kind="stable")[:max_det]]


def flip_boxes_x(boxes: np.ndarray, orig_w: int) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    out = boxes.copy()
    nx1 = np.clip(float(orig_w) - out[:, 2], 0.0, float(orig_w))
    nx2 = np.clip(float(orig_w) - out[:, 0], 0.0, float(orig_w))
    out[:, 0] = nx1
    out[:, 2] = nx2
    return out


def summarize(m: dict) -> dict:
    pc = m["per_class"]
    d9 = float(np.mean([pc.get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in DENSE9]))
    r3 = float(np.mean([pc.get(c, {"mAP50-95": 0.0})["mAP50-95"] for c in RARE3]))
    return {
        "mAP50-95": round(m["mAP50-95"], 5),
        "mAP50": round(m["mAP50"], 4),
        "mAP75": round(m["mAP75"], 4),
        "dense9": round(d9, 5),
        "rare3": round(r3, 5),
    }


@torch.no_grad()
def infer_fold_views(
    ckpt_path: Path,
    img_paths: list[Path],
    local_cfg: dict,
    img_hw: tuple[int, int] = (704, 1280),
    batch_size: int = 6,
    cand_k: int = 200,
    with_gt: bool = True,
) -> list[dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("model") or ck
    arch = ck.get("arch", "rgbir_dual")
    model = build_multimodal_dfine(DEFAULT_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None, arch=arch)
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    h_in, w_in = img_hw
    g = int(local_cfg["grid"])
    fw, fh = float(local_cfg["fw"]), float(local_cfg["fh"])
    p_rules = local_cfg["params"]
    edge_margin = 8

    out_recs = []
    t0 = monotonic()
    tiles_total = 0

    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        triplets = [read_three_modal_arrays(p, include_raw_int=False) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        tensors = [pack_three_modal_tensor(*t, h_in, w_in) for t in triplets]

        orig_g = predict_batch(model, tensors, shapes, max_det=cand_k, conf_thr=0.001)
        flip_tensors = [torch.flip(t, dims=[-1]) for t in tensors]
        flip_raw = predict_batch(model, flip_tensors, shapes, max_det=cand_k, conf_thr=0.001)
        hflip_g = [flip_boxes_x(b, w) for b, (_, w) in zip(flip_raw, shapes)]

        lmaps = [{} for _ in chunk]
        reqs = []
        for bi, ((h, w), base) in enumerate(zip(shapes, orig_g)):
            if max(h, w) <= 1024:
                continue
            # Use top-100 base for tile trigger parity with export_cv5_wbf.py
            base100 = base[:100]
            small = _box_area(base100, h, w) < p_rules["small_area"]
            rects = _tile_rects(h, w, g, fw, fh)
            for tile in sorted(set(_cell_index(base100[small], h, w, g).tolist())):
                reqs.append((bi, int(tile), rects[int(tile)]))
        tiles_total += len(reqs)

        for ts in range(0, len(reqs), batch_size):
            sub = reqs[ts : ts + batch_size]
            ct, cs = [], []
            for bi, _, (x0, y0, x1, y1) in sub:
                rgb, ir, d = triplets[bi]
                ct.append(pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d[y0:y1, x0:x1], h_in, w_in))
                cs.append((y1 - y0, x1 - x0))
            tpreds = predict_batch(model, ct, cs, max_det=150, conf_thr=0.001)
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
                lmaps[bi][tile] = boxes.astype(np.float32)

        for p, (h, w), og, hg, lmap in zip(chunk, shapes, orig_g, hflip_g, lmaps):
            rec = {
                "stem": p.stem,
                "ext": p.suffix.lower(),
                "sub": image_subdomain(p),
                "hw": (h, w),
                "orig_g": og.astype(np.float32),
                "hflip_g": hg.astype(np.float32),
                "lmap": lmap,
            }
            if with_gt:
                cls, xyxy = load_yolo_labels(p, label_dir=None)
                gt_px = xyxy * np.array([w, h, w, h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
                tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001) if len(xyxy) else np.zeros((0,), dtype=bool)
                rec["gt"] = gt_px
                rec["gt_cls"] = cls
                rec["tiny"] = tiny
            out_recs.append(rec)

    print(f"  Cached {ckpt_path.parent.parent.name}/{ckpt_path.name}: {len(img_paths)} imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return out_recs


def build_pred_from_rec(rec: dict, local_cfg: dict, mode: str, w_hflip: float = 1.0, wbf_iou: float = 0.60,
                        min_side: float = 12.0, nms_iou: float = 0.85, jpg_zero_prior: bool = False,
                        pre_k: int = 200) -> np.ndarray:
    h, w = rec["hw"]
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]

    if mode == "global":
        pred = rec["orig_g"][:100]
    elif mode == "local_base":
        pred = fuse_local_tiles(rec["orig_g"][:100], rec["lmap"], h, w, g, p_rules, max_det=100) if rec["lmap"] else rec["orig_g"][:100]
    elif mode == "flat_local_hflip":
        loc = fuse_local_tiles(rec["orig_g"][:pre_k], rec["lmap"], h, w, g, p_rules, max_det=pre_k) if rec["lmap"] else rec["orig_g"][:pre_k]
        pred = wbf_weighted([loc, rec["hflip_g"][:pre_k]], weights=[1.0, w_hflip], iou_thr=wbf_iou, max_det=200)
    elif mode == "hflip_then_local":
        gf = wbf_weighted([rec["orig_g"][:pre_k], rec["hflip_g"][:pre_k]], weights=[1.0, w_hflip], iou_thr=wbf_iou, max_det=pre_k)
        pred = fuse_local_tiles(gf, rec["lmap"], h, w, g, p_rules, max_det=200) if rec["lmap"] else gf
    else:
        raise ValueError(mode)

    if jpg_zero_prior and rec["ext"] == ".jpg" and len(pred):
        keep = np.array([int(c) not in JPG_ZERO_CLASSES for c in pred[:, 5]], dtype=bool)
        pred = pred[keep]

    return apply_export_postproc(pred, min_side=min_side, nms_iou=nms_iou, max_det=100)


def eval_config(fold_caches: dict[int, list[dict]], local_cfg: dict, **kwargs) -> tuple[dict, dict[int, float]]:
    all_recs = []
    per_fold = {}
    for k in sorted(fold_caches.keys()):
        f_recs = []
        for rec in fold_caches[k]:
            pr = build_pred_from_rec(rec, local_cfg, **kwargs)
            f_recs.append({"gt": rec["gt"], "gt_cls": rec["gt_cls"], "tiny": rec["tiny"], "pred": pr, "sub": rec["sub"]})
        m = compute_metrics(f_recs)
        per_fold[k] = round(m["mAP50-95"], 5)
        all_recs.extend(f_recs)
    m_all = compute_metrics(all_recs)
    return summarize(m_all), per_fold


def export_flat_hflip_wbf(
    ckpts: list[Path],
    local_cfg: dict,
    out_dir: Path,
    w_hflip: float,
    wbf_iou: float,
    min_side: float,
    nms_iou: float,
    jpg_zero_prior: bool,
    batch_size: int = 6,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_images = sorted(p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}
    assert len(expected) == 1000

    t0 = monotonic()
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]
    per_view_preds: list[list[np.ndarray]] = []
    view_weights: list[float] = []
    shapes_all: list[tuple[int, int]] = []
    exts_all: list[str] = []
    ckpt_hashes = {}

    for ckpt in ckpts:
        ckpt_hashes[str(ckpt)] = sha256_file(ckpt)
        recs = infer_fold_views(ckpt, all_images, local_cfg, img_hw=(704, 1280), batch_size=batch_size, cand_k=200, with_gt=False)
        loc_list, flip_list = [], []
        for r in recs:
            h, w = r["hw"]
            loc = fuse_local_tiles(r["orig_g"][:200], r["lmap"], h, w, g, p_rules, max_det=200) if r["lmap"] else r["orig_g"][:200]
            loc_list.append(loc.astype(np.float32))
            flip_list.append(r["hflip_g"][:200].astype(np.float32))
        per_view_preds.append(loc_list)
        view_weights.append(1.0)
        if w_hflip > 0.0:
            per_view_preds.append(flip_list)
            view_weights.append(w_hflip)
        shapes_all = [r["hw"] for r in recs]
        exts_all = [r["ext"] for r in recs]

    staged = out_dir / "results.zip.tmp"
    dest = out_dir / "results.zip"
    written = set()
    class_counts = Counter()
    high_conf_counts = Counter()
    empties = at_cap = 0
    tri_001147 = []

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for idx, p in enumerate(all_images):
            name = f"{p.stem}.txt"
            h, w = shapes_all[idx]
            fused = wbf_weighted([v[idx] for v in per_view_preds], weights=view_weights, iou_thr=wbf_iou, max_det=200)
            if jpg_zero_prior and exts_all[idx] == ".jpg" and len(fused):
                keep = np.array([int(c) not in JPG_ZERO_CLASSES for c in fused[:, 5]], dtype=bool)
                fused = fused[keep]
            fused = apply_export_postproc(fused, min_side=min_side, nms_iou=nms_iou, max_det=100)
            if p.stem == "001147":
                tri_001147 = [round(float(r[4]), 3) for r in fused if int(r[5]) == 11 and float(r[4]) >= 0.20]

            if len(fused):
                corners = np.clip(fused[:, :4] / np.array([w, h, w, h], dtype=np.float32), 0.0, 1.0)
                xy = (corners[:, :2] + corners[:, 2:]) / 2.0
                wh = corners[:, 2:] - corners[:, :2]
                scores = np.clip(fused[:, 4], 0.0, 1.0)
                keep = (wh > 0.0).all(axis=1)
                values = np.column_stack((fused[:, 5], xy, wh, scores))[keep]
            else:
                values = np.zeros((0, 6), dtype=np.float32)

            assert 0 <= len(values) <= 100 and np.isfinite(values).all()
            records = [f"{int(row[0])} " + " ".join(f"{val:.9g}" for val in row[1:]) for row in values]
            archive.writestr(name, "\n".join(records) + ("\n" if records else ""))
            written.add(name)
            class_counts.update(int(row[0]) for row in values)
            high_conf_counts.update(int(row[0]) for row in values if row[5] >= 0.25)
            empties += int(len(values) == 0)
            at_cap += int(len(values) == 100)

    assert written == expected
    with ZipFile(staged) as archive:
        assert set(archive.namelist()) == expected and len(archive.namelist()) == 1000 and archive.testzip() is None
    staged.replace(dest)

    summary = {
        "candidate": out_dir.name,
        "n_checkpoints": len(ckpts),
        "n_flat_views": len(per_view_preds),
        "view_weights": view_weights,
        "checkpoints": ckpt_hashes,
        "options": {
            "img_hw": [704, 1280],
            "w_hflip": w_hflip,
            "wbf_iou": wbf_iou,
            "min_side": min_side,
            "nms_iou": nms_iou,
            "jpg_zero_prior": jpg_zero_prior,
            "pre_wbf_k": 200,
            "max_det": 100,
        },
        "files": len(written),
        "empty_files": empties,
        "images_at_box_cap": at_cap,
        "boxes": int(sum(class_counts.values())),
        "boxes_conf_ge_025": int(sum(high_conf_counts.values())),
        "category_box_counts_conf_ge_025": {str(i): int(high_conf_counts[i]) for i in range(len(CLASS_NAMES))},
        "sanity_001147_tricycle": tri_001147,
        "zip_bytes": dest.stat().st_size,
        "zip_sha256": sha256_file(dest),
        "seconds": round(monotonic() - t0, 2),
    }
    (out_dir / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-path", type=Path, default=ROOT / "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/1213_rgbir_cv5_flat_hflip_wbf")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    local_cfg_path = ROOT / "config/infer/local_g3_42x45.json"
    local_cfg_raw = local_cfg_path.read_text(encoding="utf-8")
    local_cfg = json.loads(local_cfg_raw)
    local_cfg_sha = hashlib.sha256(local_cfg_raw.encode("utf-8")).hexdigest()
    local_geom = local_cfg_geometry(local_cfg)
    split_dir = ROOT / "data/splits/kfold5_stratified_s20261210"
    ckpts = [ROOT / f"runs/1211_rgbir_cv5_f{k}/weights/swa.pt" for k in range(5)]
    ckpt_hashes = {str(k): sha256_file(cp) for k, cp in enumerate(ckpts) if cp.is_file()}
    meta_path = args.cache_path.with_suffix(".meta.json")

    cache_valid = False
    if args.cache_path.is_file():
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cache_valid = (
                meta.get("local_geom") == local_geom
                and meta.get("img_hw") == [704, 1280]
                and (not ckpt_hashes or meta.get("ckpt_hashes") == ckpt_hashes)
            )
            if not cache_valid:
                print(f"[CACHE INVALIDATED] Metadata mismatch in {meta_path}; rebuilding {args.cache_path}", flush=True)
        elif local_geom == LEGACY_DEFAULT_LOCAL_GEOM:
            cache_valid = True
            print(f"[CACHE WARN] Legacy OOF cache without .meta.json (accepted for default local_geom): {args.cache_path}", flush=True)
        else:
            print(f"[CACHE INVALIDATED] Legacy OOF cache cannot be reused with non-default local_geom={local_geom}", flush=True)

    if cache_valid:
        print(f"Loading existing OOF cache: {args.cache_path}", flush=True)
        with open(args.cache_path, "rb") as f:
            fold_caches = pickle.load(f)
    else:
        print("=== [STAGE 1.1] Building 2,000-image OOF cache (orig_g + hflip_g + fixed local, k=200) ===", flush=True)
        fold_caches = {}
        for k in range(5):
            val_paths = [Path(ln.strip()) for ln in (split_dir / f"fold_{k}/val.txt").read_text().splitlines() if ln.strip()]
            fold_caches[k] = infer_fold_views(ckpts[k], val_paths, local_cfg, img_hw=(704, 1280), batch_size=args.batch, cand_k=200, with_gt=True)
        args.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.cache_path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(fold_caches, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(args.cache_path)
        meta_path.write_text(
            json.dumps(
                {
                    "schema": 2,
                    "local_cfg_sha256": local_cfg_sha,
                    "local_geom": local_geom,
                    "img_hw": [704, 1280],
                    "ckpt_hashes": ckpt_hashes,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved OOF cache -> {args.cache_path} ({args.cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    print("\n=== [STAGE 1.2] Strict Nested 5-Fold (>=4/5 Folds Positive) OOF Audit ===", flush=True)
    m_glob, pf_glob = eval_config(fold_caches, local_cfg, mode="global", min_side=12.0, nms_iou=0.85)
    m_base, pf_base = eval_config(fold_caches, local_cfg, mode="local_base", min_side=12.0, nms_iou=0.85)
    print(f"  [Baseline Global + PP    ] OOF={m_glob} | folds={pf_glob}", flush=True)
    print(f"  [Baseline FixedLocal + PP] OOF={m_base} | folds={pf_base}", flush=True)

    # Audit fixed-local per-class win count across 5 folds
    print("\n  Fixed-Local vs Global per-class win count across 5 folds:", flush=True)
    cls_wins = {c: 0 for c in CLASS_NAMES}
    cls_diffs = {c: [] for c in CLASS_NAMES}
    for k in range(5):
        rg = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"],
               "pred": build_pred_from_rec(r, local_cfg, mode="global", min_side=12.0, nms_iou=0.85)} for r in fold_caches[k]]
        rl = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"],
               "pred": build_pred_from_rec(r, local_cfg, mode="local_base", min_side=12.0, nms_iou=0.85)} for r in fold_caches[k]]
        mg, ml = compute_metrics(rg)["per_class"], compute_metrics(rl)["per_class"]
        for c in CLASS_NAMES:
            d = ml[c]["mAP50-95"] - mg[c]["mAP50-95"]
            cls_diffs[c].append(round(d, 4))
            if d > 0:
                cls_wins[c] += 1
    for c in CLASS_NAMES:
        print(f"    {c:12s}: wins={cls_wins[c]}/5 | mean_diff={np.mean(cls_diffs[c]):+.4f} | folds={cls_diffs[c]}", flush=True)

    # Sweep flat HFlip WBF configs with strict >=4/5 fold gate
    candidates = [
        ("flat_local_hflip_w1.0_iou0.60", dict(mode="flat_local_hflip", w_hflip=1.0, wbf_iou=0.60, min_side=12.0, nms_iou=0.85, jpg_zero_prior=False)),
        ("flat_local_hflip_w0.8_iou0.60", dict(mode="flat_local_hflip", w_hflip=0.8, wbf_iou=0.60, min_side=12.0, nms_iou=0.85, jpg_zero_prior=False)),
        ("flat_local_hflip_w0.6_iou0.60", dict(mode="flat_local_hflip", w_hflip=0.6, wbf_iou=0.60, min_side=12.0, nms_iou=0.85, jpg_zero_prior=False)),
        ("flat_local_hflip_w1.0_iou0.55", dict(mode="flat_local_hflip", w_hflip=1.0, wbf_iou=0.55, min_side=12.0, nms_iou=0.85, jpg_zero_prior=False)),
        ("flat_local_hflip_w1.0_iou0.65", dict(mode="flat_local_hflip", w_hflip=1.0, wbf_iou=0.65, min_side=12.0, nms_iou=0.85, jpg_zero_prior=False)),
        ("hflip_then_local_w1.0_iou0.60", dict(mode="hflip_then_local", w_hflip=1.0, wbf_iou=0.60, min_side=12.0, nms_iou=0.85, jpg_zero_prior=False)),
        ("flat_local_hflip_w1.0_jpgprior", dict(mode="flat_local_hflip", w_hflip=1.0, wbf_iou=0.60, min_side=12.0, nms_iou=0.85, jpg_zero_prior=True)),
        ("flat_local_hflip_w0.8_jpgprior", dict(mode="flat_local_hflip", w_hflip=0.8, wbf_iou=0.60, min_side=12.0, nms_iou=0.85, jpg_zero_prior=True)),
        ("local_base_jpgprior", dict(mode="local_base", min_side=12.0, nms_iou=0.85, jpg_zero_prior=True)),
    ]

    report = {"baseline_global": {"oof": m_glob, "folds": pf_glob}, "baseline_fixed_local": {"oof": m_base, "folds": pf_base}, "candidates": {}}
    best_name, best_cfg, best_score = None, None, m_base["mAP50-95"]

    print("\n  Candidate Sweep vs Baseline FixedLocal:", flush=True)
    for cname, cfg in candidates:
        m, pf = eval_config(fold_caches, local_cfg, **cfg)
        wins = sum(1 for k in range(5) if pf[k] > pf_base[k])
        diff = round(m["mAP50-95"] - m_base["mAP50-95"], 5)
        report["candidates"][cname] = {"oof": m, "folds": pf, "wins_vs_base": wins, "diff_vs_base": diff, "cfg": cfg}
        print(f"    {cname:32s} | OOF={m['mAP50-95']:.5f} ({diff:+.5f}, d9={m['dense9']:.5f}, r3={m['rare3']:.5f}, m75={m['mAP75']:.4f}) | wins={wins}/5", flush=True)
        # Require >=4/5 folds positive and flat_local_hflip compatible for 10-view flat export
        if wins >= 4 and cfg["mode"] == "flat_local_hflip" and m["mAP50-95"] > best_score:
            best_score = m["mAP50-95"]
            best_name = cname
            best_cfg = cfg

    # Verify jpg_zero_prior isolated delta before allowing it
    jpg_isolated_wins = report["candidates"]["local_base_jpgprior"]["wins_vs_base"]
    if best_cfg is not None and best_cfg.get("jpg_zero_prior") and jpg_isolated_wins < 4:
        print(f"  [Guard] jpg_zero_prior isolated wins={jpg_isolated_wins}/5 (<4); disabling jpg_zero_prior.", flush=True)
        best_cfg = {**best_cfg, "jpg_zero_prior": False}

    audit_path = ROOT / "runs/1211_rgbir_cv5_oof/stage1_nested_audit.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 1 nested audit -> {audit_path}", flush=True)

    if args.skip_export:
        return

    if best_cfg is not None and (best_score - m_base["mAP50-95"]) >= 0.0010:
        print(f"\n=== [STAGE 1.3] WINNER PASSED >=4/5 GATE: {best_name} (+{best_score - m_base['mAP50-95']:.5f}) -> Exporting Test1000 ===", flush=True)
        export_flat_hflip_wbf(
            ckpts=ckpts,
            local_cfg=local_cfg,
            out_dir=args.out_dir,
            w_hflip=best_cfg["w_hflip"],
            wbf_iou=best_cfg["wbf_iou"],
            min_side=best_cfg["min_side"],
            nms_iou=best_cfg["nms_iou"],
            jpg_zero_prior=best_cfg.get("jpg_zero_prior", False),
            batch_size=args.batch,
        )
    else:
        print("\n=== [STAGE 1.3] No candidate passed >=4/5 gate with >=+0.0010 gain; skipping Test1000 export. ===", flush=True)


if __name__ == "__main__":
    main()
