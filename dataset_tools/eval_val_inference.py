"""Evaluate any trained 3-modal checkpoint (D-FINE or MM-GroundingDINO) on a validation list
with optional local-view tiling (local_g3_42x45) and subdomain-specific .jpg inference resolution.

Designed to test Item 7 (subdomain-specific resolution / tiling) cleanly on local K-fold val sets
without burning blind leaderboard submissions.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from prml.multimodal_dfine import build_multimodal_dfine, read_three_modal_arrays
from prml.multimodal_mmgdino import build_multimodal_mmgdino, build_prml12_text_inputs
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    _box_area,
    _cell_index,
    _tile_rects,
    compute_metrics,
    fuse_local_tiles,
    load_yolo_labels,
    pack_three_modal_tensor,
    predict_batch as predict_batch_dfine,
)
from train_prml_mmgdino_3modal import (
    image_subdomain,
    pack_three_modal_mmgdino,
    predict_batch as predict_batch_mmgdino,
)


def parse_hw(s: str | None) -> tuple[int, int] | None:
    if not s:
        return None
    parts = [int(x.strip()) for x in s.replace("x", ",").split(",") if x.strip()]
    assert len(parts) == 2, f"Expected H,W or HxW, got {s}"
    return (parts[0], parts[1])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", type=str, required=True, choices=["dfine", "mmgdino"])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--val-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt")
    ap.add_argument("--local-config", type=Path, default=None)
    ap.add_argument("--png-hw", type=str, default="704,1280")
    ap.add_argument("--jpg-hw", type=str, default="", help="Optional separate H,W for .jpg subdomain (Item 7)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    png_h, png_w = parse_hw(args.png_hw)
    jpg_hw = parse_hw(args.jpg_hw) if args.jpg_hw else (png_h, png_w)
    jpg_h, jpg_w = jpg_hw
    val_paths = [Path(ln.strip()) for ln in args.val_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    local_cfg = json.loads(args.local_config.read_text(encoding="utf-8")) if args.local_config else None

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt.get("model") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    if args.family == "dfine":
        wdir = args.weights or (ROOT.parent / "weights/dfine-xlarge-obj2coco")
        arch = ckpt.get("arch", "midfusion")
        model = build_multimodal_dfine(wdir, num_labels=len(CLASS_NAMES), warm_map=None, arch=arch)
        model.load_state_dict(sd, strict=True)
        model.cuda().eval()
        text_pack = None
        pack_fn = pack_three_modal_tensor
        infer_fn = lambda ts, shs: predict_batch_dfine(model, ts, shs, max_det=args.max_det, conf_thr=args.conf)
    else:
        wdir = args.weights or (ROOT.parent / "weights/mm-grounding-dino-large-all")
        rgb_only = bool(ckpt.get("rgb_only", False))
        model = build_multimodal_mmgdino(wdir, freeze_text_backbone=True, grad_ckpt=False, rgb_only_arch=rgb_only)
        model.load_state_dict(sd, strict=True)
        model.cuda().eval()
        text_pack = build_prml12_text_inputs(wdir, device="cuda")
        pack_fn = pack_three_modal_mmgdino
        infer_fn = lambda ts, shs: predict_batch_mmgdino(model, text_pack, ts, shs, max_det=args.max_det, conf_thr=args.conf)

    # Group by (target_h, target_w) so batches have uniform spatial shape.
    grouped: dict[tuple[int, int], list[Path]] = {}
    for p in val_paths:
        hw = (jpg_h, jpg_w) if p.suffix.lower() == ".jpg" else (png_h, png_w)
        grouped.setdefault(hw, []).append(p)

    records = []
    tiles_total = 0
    edge_margin = 2.0
    t0 = monotonic()
    bs = max(1, args.batch)

    for (th, tw), paths in grouped.items():
        for start in range(0, len(paths), bs):
            chunk = paths[start : start + bs]
            triplets, shapes, tensors = [], [], []
            for p in chunk:
                rgb, ir, d2 = read_three_modal_arrays(p, include_raw_int=False)
                triplets.append((rgb, ir, d2))
                shapes.append(rgb.shape[:2])
                tensors.append(pack_fn(rgb, ir, d2, th, tw))

            base_preds = infer_fn(tensors, shapes)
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
                for ts in range(0, len(tile_reqs), bs):
                    sub = tile_reqs[ts : ts + bs]
                    ct, cs = [], []
                    for bi, _, (x0, y0, x1, y1) in sub:
                        rgb, ir, d2 = triplets[bi]
                        ct.append(pack_fn(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d2[y0:y1, x0:x1], png_h, png_w))
                        cs.append((y1 - y0, x1 - x0))
                    tp = infer_fn(ct, cs)
                    for (bi, tile, (x0, y0, x1, y1)), boxes in zip(sub, tp):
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
                h, w = shapes[bi]
                pred = (
                    fuse_local_tiles(base_preds[bi], local_maps[bi], h, w, int(local_cfg["grid"]), local_cfg["params"], max_det=args.max_det)
                    if local_cfg is not None
                    else base_preds[bi]
                )
                gt_cls, gt_xyxy = load_yolo_labels(p, dedup_iou=0.0)
                gt_px = (gt_xyxy * np.array([w, h, w, h], dtype=np.float32)).astype(np.float32) if len(gt_xyxy) else np.zeros((0, 4), dtype=np.float32)
                areas = (gt_px[:, 2] - gt_px[:, 0]) * (gt_px[:, 3] - gt_px[:, 1]) if len(gt_px) else np.zeros((0,), dtype=np.float32)
                records.append({
                    "path": str(p),
                    "ext": p.suffix.lower(),
                    "subdomain": image_subdomain(p),
                    "gt": gt_px,
                    "gt_cls": gt_cls.astype(np.float32),
                    "tiny": (areas / float(h * w)) < 0.001,
                    "pred": pred.astype(np.float32),
                })

    report = {
        "family": args.family,
        "checkpoint": str(args.checkpoint),
        "val_list": str(args.val_list),
        "png_hw": [png_h, png_w],
        "jpg_hw": [jpg_h, jpg_w],
        "local_config": str(args.local_config) if args.local_config else None,
        "tiles_evaluated": tiles_total,
        "elapsed_sec": round(monotonic() - t0, 1),
        "all": compute_metrics(records),
        "jpg_360p": compute_metrics(records, lambda r: r["ext"] == ".jpg"),
        "png_6dig": compute_metrics(records, lambda r: r["subdomain"] == "png_6dig"),
        "png_clip": compute_metrics(records, lambda r: r["subdomain"] == "png_clip"),
    }
    print(
        f"[{args.family}] png={png_h}x{png_w} jpg={jpg_h}x{jpg_w} local={bool(local_cfg)} ({report['elapsed_sec']}s) | "
        f"ALL={report['all']['mAP50-95']:.5f} (50={report['all']['mAP50']:.4f}) | "
        f"jpg={report['jpg_360p']['mAP50-95']:.4f} p6={report['png_6dig']['mAP50-95']:.4f} pc={report['png_clip']['mAP50-95']:.4f}",
        flush=True,
    )
    per = " | ".join(f"{k}:{v['mAP50-95']:.3f}" for k, v in report["all"]["per_class"].items())
    print(f"  per-cls: {per}", flush=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
