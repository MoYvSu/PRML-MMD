"""Export Test1000 results.zip via multi-fold Weighted Boxes Fusion (WBF) over same-architecture CV5 checkpoints.

Runs global + optional local_g3_42x45 inference per fold on Test1000, fuses all folds with
standard class-wise WBF (confidence-weighted boxes, score = sum(scores) / N_models), applies
OOF-verified min_side + high-IoU same-class NMS post-processing, and writes verified results.zip + export.json.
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
    fuse_local_tiles,
    pack_three_modal_tensor,
    predict_batch,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wbf_multi_model(
    preds_per_model: list[np.ndarray],
    iou_thr: float = 0.60,
    max_det: int = 100,
) -> np.ndarray:
    """Standard class-wise Weighted Boxes Fusion across N same-architecture models.

    Each input array has shape [K, 6] = [x1, y1, x2, y2, score, cls] in pixel coordinates.
    """
    n_models = len(preds_per_model)
    out_rows = []
    for ci in range(len(CLASS_NAMES)):
        all_b = []
        for mi, arr in enumerate(preds_per_model):
            if len(arr) == 0:
                continue
            sub = arr[arr[:, 5] == ci]
            for row in sub:
                all_b.append((float(row[4]), float(row[0]), float(row[1]), float(row[2]), float(row[3]), mi))
        if not all_b:
            continue
        all_b.sort(key=lambda x: -x[0])

        # Greedy WBF clustering: at most one box per model per cluster to avoid merging crowded neighbors
        clusters: list[dict] = []
        for sc, x1, y1, x2, y2, mi in all_b:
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
                cl["sum_w"] += sc
                cl["sum_wb"] += sc * box
                cl["wbox"] = cl["sum_wb"] / max(1e-8, cl["sum_w"])
            else:
                clusters.append(
                    {
                        "models": {mi},
                        "sum_w": sc,
                        "sum_wb": sc * box,
                        "wbox": box.copy(),
                    }
                )
        for cl in clusters:
            wb = cl["wbox"]
            fused_sc = cl["sum_w"] / float(n_models)
            out_rows.append([float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]), float(fused_sc), float(ci)])

    if not out_rows:
        return np.zeros((0, 6), dtype=np.float32)
    arr = np.asarray(out_rows, dtype=np.float32)
    return arr[np.argsort(-arr[:, 4], kind="stable")[: max_det * 2]]


@torch.no_grad()
def infer_one_checkpoint(
    ckpt_path: Path,
    all_images: list[Path],
    local_cfg: dict | None,
    img_hw: tuple[int, int],
    batch_size: int,
    conf_thr: float = 0.001,
    max_det: int = 100,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("model") or ck
    arch = ck.get("arch", "rgbir_dual")
    model = build_multimodal_dfine(DEFAULT_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None, arch=arch)
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    img_h, img_w = img_hw
    edge_margin = 8
    preds_all: list[np.ndarray] = []
    shapes_all: list[tuple[int, int]] = []
    tiles_total = 0
    t0 = monotonic()

    for start in range(0, len(all_images), batch_size):
        chunk = all_images[start : start + batch_size]
        triplets = [read_three_modal_arrays(p, include_raw_int=False) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        base_preds = predict_batch(
            model,
            [pack_three_modal_tensor(*t, img_h, img_w) for t in triplets],
            shapes,
            max_det=max_det,
            conf_thr=conf_thr,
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
                # Match OOF cache & DEIMv2 export: only top-100 global boxes trigger local crops
                b100 = base[:100]
                small = _box_area(b100, h, w) < p_rules["small_area"]
                rects = _tile_rects(h, w, g, fw, fh)
                for tile in sorted(set(_cell_index(b100[small], h, w, g).tolist())):
                    tile_reqs.append((bi, int(tile), rects[int(tile)]))
            tiles_total += len(tile_reqs)

            tile_max_det = min(max_det, 150)
            for ts in range(0, len(tile_reqs), batch_size):
                sub = tile_reqs[ts : ts + batch_size]
                crops_t, crops_sh = [], []
                for bi, _, (x0, y0, x1, y1) in sub:
                    rgb, ir, d = triplets[bi]
                    crops_t.append(pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d[y0:y1, x0:x1], img_h, img_w))
                    crops_sh.append((y1 - y0, x1 - x0))
                tpreds = predict_batch(model, crops_t, crops_sh, max_det=tile_max_det, conf_thr=conf_thr)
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
            if local_cfg is not None:
                pred = fuse_local_tiles(base_preds[bi], local_maps[bi], h, w, int(local_cfg["grid"]), local_cfg["params"], max_det=max_det)
            else:
                pred = base_preds[bi]
            preds_all.append(pred.astype(np.float32))
            shapes_all.append((h, w))

    print(f"  Inferred {ckpt_path.parent.parent.name}/{ckpt_path.name}: 1000 imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return preds_all, shapes_all, tiles_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--local-config", type=Path, default=ROOT / "config/infer/local_g3_42x45.json")
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ap.add_argument("--img-h", type=int, default=704)
    ap.add_argument("--img-w", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--wbf-iou", type=float, default=0.60)
    ap.add_argument("--min-side", type=float, default=12.0)
    ap.add_argument("--nms-iou", type=float, default=0.85)
    ap.add_argument("--max-det", type=int, default=100)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    local_cfg = json.loads(args.local_config.read_text(encoding="utf-8")) if args.local_config else None
    all_images = sorted(p for p in args.test_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}
    assert len(expected) == len(all_images) == 1000

    t0 = monotonic()
    per_model_preds: list[list[np.ndarray]] = []
    shapes_all: list[tuple[int, int]] = []
    total_tiles = 0
    ckpt_hashes = {}
    for ckpt in args.checkpoints:
        ckpt_hashes[str(ckpt)] = sha256_file(ckpt)
        preds, shapes, tiles = infer_one_checkpoint(
            ckpt, all_images, local_cfg=local_cfg, img_hw=(args.img_h, args.img_w),
            batch_size=args.batch, conf_thr=0.001, max_det=args.max_det,
        )
        per_model_preds.append(preds)
        shapes_all = shapes
        total_tiles += tiles

    staged = args.output_dir / "results.zip.tmp"
    dest = args.output_dir / "results.zip"
    written = set()
    class_counts = Counter()
    high_conf_counts = Counter()
    empties = 0
    at_cap = 0
    tri_001147 = []

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for idx, p in enumerate(all_images):
            name = f"{p.stem}.txt"
            h, w = shapes_all[idx]
            fused = wbf_multi_model([m[idx] for m in per_model_preds], iou_thr=args.wbf_iou, max_det=args.max_det)
            fused = apply_export_postproc(fused, min_side=args.min_side, nms_iou=args.nms_iou, max_det=args.max_det)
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

            assert 0 <= len(values) <= args.max_det and np.isfinite(values).all()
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

    summary = {
        "candidate": args.output_dir.name,
        "n_models": len(args.checkpoints),
        "checkpoints": ckpt_hashes,
        "options": {
            "img_hw": [args.img_h, args.img_w],
            "wbf_iou": args.wbf_iou,
            "min_side": args.min_side,
            "nms_iou": args.nms_iou,
            "max_det": args.max_det,
        },
        "local_config": local_cfg,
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
