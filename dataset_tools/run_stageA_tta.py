"""Stage A: Validate zero-training Global TTA (HFlip / High-Res 832x1472) on unseen OOF folds (fold_0 + fold_1 = 800 imgs),
auto-select the best TTA mode, and export weighted 7-model WBF (CV5 + full_s1 + full_s2) -> results/1212_rgbir_cv7_tta_wbf/.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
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
    predict_batch_hflip_wbf,
)
from train_prml_mmgdino_3modal import image_subdomain

DENSE9 = ("person", "animal", "seat", "sign", "bicycle", "car", "light", "garbage can", "uav")
RARE3 = ("boat", "ball", "tricycle")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wbf_weighted(
    preds_per_model: list[np.ndarray],
    weights: list[float] | None = None,
    iou_thr: float = 0.60,
    max_det: int = 100,
) -> np.ndarray:
    """Weighted Boxes Fusion supporting unequal model weights (at most 1 box per model per cluster)."""
    n_models = len(preds_per_model)
    ws = [1.0] * n_models if weights is None else [float(w) for w in weights]
    w_sum = sum(ws)
    out_rows = []
    for ci in range(len(CLASS_NAMES)):
        all_b = []
        for mi, arr in enumerate(preds_per_model):
            if len(arr) == 0:
                continue
            w_m = ws[mi]
            sub = arr[arr[:, 5] == ci]
            for row in sub:
                all_b.append((float(row[4]) * w_m, float(row[0]), float(row[1]), float(row[2]), float(row[3]), mi))
        if not all_b:
            continue
        all_b.sort(key=lambda x: -x[0])
        clusters: list[dict] = []
        for wsc, x1, y1, x2, y2, mi in all_b:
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
                cl["sum_wb"] += wsc * box
                cl["wbox"] = cl["sum_wb"] / max(1e-8, cl["sum_w"])
            else:
                clusters.append({"models": {mi}, "sum_w": wsc, "sum_wb": wsc * box, "wbox": box.copy()})
        for cl in clusters:
            wb = cl["wbox"]
            out_rows.append([float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]), float(cl["sum_w"] / w_sum), float(ci)])
    if not out_rows:
        return np.zeros((0, 6), dtype=np.float32)
    arr = np.asarray(out_rows, dtype=np.float32)
    return arr[np.argsort(-arr[:, 4], kind="stable")[: max_det * 2]]


@torch.no_grad()
def predict_global_tta(
    model,
    triplets: list[tuple],
    shapes: list[tuple[int, int]],
    mode: str,
    max_det: int = 100,
    conf_thr: float = 0.001,
) -> list[np.ndarray]:
    """mode in {'base704', 'hflip704', 'ms704_832', 'hflip_ms704_832'}."""
    t704 = [pack_three_modal_tensor(*t, 704, 1280) for t in triplets]
    if mode == "base704":
        return predict_batch(model, t704, shapes, max_det=max_det, conf_thr=conf_thr)
    if mode == "hflip704":
        return predict_batch_hflip_wbf(model, t704, shapes, max_det=max_det, conf_thr=conf_thr, iou_thr=0.60)
    t832 = [pack_three_modal_tensor(*t, 832, 1472) for t in triplets]
    if mode == "ms704_832":
        p1 = predict_batch(model, t704, shapes, max_det=max_det, conf_thr=conf_thr)
        p2 = predict_batch(model, t832, shapes, max_det=max_det, conf_thr=conf_thr)
        return [wbf_weighted([a, b], [1.0, 1.0], iou_thr=0.60, max_det=max_det)[:max_det] for a, b in zip(p1, p2)]
    if mode == "hflip_ms704_832":
        p1 = predict_batch_hflip_wbf(model, t704, shapes, max_det=max_det, conf_thr=conf_thr, iou_thr=0.60)
        p2 = predict_batch_hflip_wbf(model, t832, shapes, max_det=max_det, conf_thr=conf_thr, iou_thr=0.60)
        return [wbf_weighted([a, b], [1.0, 1.0], iou_thr=0.60, max_det=max_det)[:max_det] for a, b in zip(p1, p2)]
    raise ValueError(f"Unknown TTA mode: {mode}")


@torch.no_grad()
def infer_with_tta_and_local(
    ckpt_path: Path,
    images: list[Path],
    local_cfg: dict,
    tta_mode: str,
    batch_size: int = 6,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("model") or ck
    model = build_multimodal_dfine(DEFAULT_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None, arch=ck.get("arch", "rgbir_dual"))
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    g = int(local_cfg["grid"])
    fw, fh = float(local_cfg["fw"]), float(local_cfg["fh"])
    p_rules = local_cfg["params"]
    edge_margin = 8
    preds_all, shapes_all = [], []
    tiles_total = 0
    t0 = monotonic()

    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        triplets = [read_three_modal_arrays(p, include_raw_int=False) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        base_preds = predict_global_tta(model, triplets, shapes, mode=tta_mode, max_det=100, conf_thr=0.001)

        local_maps = [{} for _ in chunk]
        tile_reqs = []
        for bi, ((h, w), base) in enumerate(zip(shapes, base_preds)):
            if max(h, w) <= 1024:
                continue
            small = _box_area(base, h, w) < p_rules["small_area"]
            rects = _tile_rects(h, w, g, fw, fh)
            for tile in sorted(set(_cell_index(base[small], h, w, g).tolist())):
                tile_reqs.append((bi, int(tile), rects[int(tile)]))
        tiles_total += len(tile_reqs)

        for ts in range(0, len(tile_reqs), batch_size):
            sub = tile_reqs[ts : ts + batch_size]
            ct, cs = [], []
            for bi, _, (x0, y0, x1, y1) in sub:
                rgb, ir, d = triplets[bi]
                ct.append(pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d[y0:y1, x0:x1], 704, 1280))
                cs.append((y1 - y0, x1 - x0))
            tpreds = predict_batch(model, ct, cs, max_det=100, conf_thr=0.001)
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

        for bi, (h, w) in enumerate(shapes):
            pred = fuse_local_tiles(base_preds[bi], local_maps[bi], h, w, g, p_rules, max_det=100)
            preds_all.append(pred.astype(np.float32))
            shapes_all.append((h, w))

    print(f"  [{tta_mode}] {ckpt_path.parent.parent.name}/{ckpt_path.name}: {len(images)} imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return preds_all, shapes_all, tiles_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/1212_rgbir_cv7_tta_wbf")
    ap.add_argument("--local-config", type=Path, default=ROOT / "config/infer/local_g3_42x45.json")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--bench-folds", default="0,1", help="Unseen folds for TTA validation (800 imgs)")
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    local_cfg = json.loads(args.local_config.read_text(encoding="utf-8"))
    split_dir = ROOT / "data/splits/kfold5_stratified_s20261210"
    bench_folds = [int(x) for x in args.bench_folds.split(",") if x.strip()]

    modes = ["base704", "hflip704", "ms704_832", "hflip_ms704_832"]
    print(f"=== [STAGE A.1] Benchmarking TTA modes on unseen folds {bench_folds} (800 imgs) ===", flush=True)
    bench_results = {}
    for mode in modes:
        recs = []
        for k in bench_folds:
            ckpt = ROOT / f"runs/1211_rgbir_cv5_f{k}/weights/swa.pt"
            val_paths = [Path(ln.strip()) for ln in (split_dir / f"fold_{k}/val.txt").read_text().splitlines() if ln.strip()]
            preds, shapes, _ = infer_with_tta_and_local(ckpt, val_paths, local_cfg, tta_mode=mode, batch_size=args.batch)
            for p, (h, w), pr in zip(val_paths, shapes, preds):
                pr = apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100)
                cls, xyxy = load_yolo_labels(p, label_dir=None)
                gt_px = xyxy * np.array([w, h, w, h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
                tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001) if len(xyxy) else np.zeros((0,), dtype=bool)
                recs.append({"gt": gt_px, "gt_cls": cls, "tiny": tiny, "pred": pr, "sub": image_subdomain(p)})
        m = compute_metrics(recs)
        d9 = float(np.mean([m["per_class"][c]["mAP50-95"] for c in DENSE9]))
        r3 = float(np.mean([m["per_class"][c]["mAP50-95"] for c in RARE3]))
        bench_results[mode] = {"mAP50-95": round(m["mAP50-95"], 5), "mAP50": round(m["mAP50"], 4), "mAP75": round(m["mAP75"], 4), "dense9": round(d9, 5), "rare3": round(r3, 5)}
        print(f"  TTA [{mode:15s}] | ALL={m['mAP50-95']:.5f} (50={m['mAP50']:.4f}, 75={m['mAP75']:.4f}) | dense9={d9:.5f} rare3={r3:.5f}", flush=True)

    # Pick best TTA mode by ALL mAP50-95 (require >= +0.0005 over base704 to pay extra compute)
    best_mode = max(modes, key=lambda md: bench_results[md]["mAP50-95"])
    if bench_results[best_mode]["mAP50-95"] < bench_results["base704"]["mAP50-95"] + 0.0005:
        best_mode = "base704"
    print(f"=== Selected winning TTA mode: {best_mode} ({bench_results[best_mode]}) ===", flush=True)

    # Stage A.2: Export weighted 7-model WBF (5 CV folds w=1.0 + full_s1 w=1.5 + full_s2 w=1.5)
    ckpts = [
        (ROOT / "runs/1211_rgbir_cv5_f0/weights/swa.pt", 1.0),
        (ROOT / "runs/1211_rgbir_cv5_f1/weights/swa.pt", 1.0),
        (ROOT / "runs/1211_rgbir_cv5_f2/weights/swa.pt", 1.0),
        (ROOT / "runs/1211_rgbir_cv5_f3/weights/swa.pt", 1.0),
        (ROOT / "runs/1211_rgbir_cv5_f4/weights/swa.pt", 1.0),
        (ROOT / "runs/1212_rgbir_full_s1/weights/swa.pt", 1.5),
        (ROOT / "runs/1212_rgbir_full_s2/weights/swa.pt", 1.5),
    ]
    all_images = sorted(p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}
    assert len(expected) == 1000

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = monotonic()
    per_model_preds, weights = [], []
    shapes_all = []
    total_tiles = 0
    ckpt_hashes = {}
    for cp, wt in ckpts:
        ckpt_hashes[str(cp)] = {"sha256": sha256_file(cp), "weight": wt}
        preds, shapes, tiles = infer_with_tta_and_local(cp, all_images, local_cfg, tta_mode=best_mode, batch_size=args.batch)
        per_model_preds.append(preds)
        weights.append(wt)
        shapes_all = shapes
        total_tiles += tiles

    staged = args.output_dir / "results.zip.tmp"
    dest = args.output_dir / "results.zip"
    written = set()
    class_counts = Counter()
    high_conf_counts = Counter()
    empties = at_cap = 0
    tri_001147 = []

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for idx, p in enumerate(all_images):
            name = f"{p.stem}.txt"
            h, w = shapes_all[idx]
            fused = wbf_weighted([m[idx] for m in per_model_preds], weights=weights, iou_thr=0.60, max_det=100)
            fused = apply_export_postproc(fused, min_side=12.0, nms_iou=0.85, max_det=100)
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
        "candidate": args.output_dir.name,
        "tta_benchmark_800imgs": bench_results,
        "selected_tta_mode": best_mode,
        "n_models": len(ckpts),
        "checkpoints": ckpt_hashes,
        "files": len(written),
        "empty_files": empties,
        "images_at_box_cap": at_cap,
        "tiles_evaluated": total_tiles,
        "boxes": int(sum(class_counts.values())),
        "boxes_conf_ge_025": int(sum(high_conf_counts.values())),
        "category_box_counts_conf_ge_025": {str(i): int(high_conf_counts[i]) for i in range(len(CLASS_NAMES))},
        "sanity_001147_tricycle": tri_001147,
        "zip_bytes": dest.stat().st_size,
        "zip_sha256": sha256_file(dest),
        "seconds": round(monotonic() - t0, 2),
    }
    (args.output_dir / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
