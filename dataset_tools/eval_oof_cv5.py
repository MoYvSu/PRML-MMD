"""Unified 2,000-image 5-fold Out-Of-Fold (OOF) evaluator for rgbir_dual / midfusion D-FINE models.

Evaluates fold_0..fold_4 on their strictly unseen validation splits (400 x 5 = 2,000 images):
  1. Per-fold mAP50-95 (mean +/- std) + Pooled 2,000-image OOF mAP50-95 / mAP50 / mAP75
  2. 9-class dense mAP vs 3-class ultra-rare mAP (boat, ball, tricycle) + 3 subdomains (jpg / png_6dig / png_clip)
  3. Pooled 2,000-image modality ablation (full vs rgb_only) on SWA checkpoints
  4. Zero-cost post-processing sweep on all 2,000 OOF images: min_side px filter + high-IoU same-class NMS
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from multimodal_config import ROOT
from prml.multimodal_dfine import build_multimodal_dfine, read_three_modal_arrays
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_WEIGHTS,
    _box_area,
    _cell_index,
    _overlap,
    _tile_rects,
    compute_metrics,
    fuse_local_tiles,
    load_yolo_labels,
    pack_three_modal_tensor,
    predict_batch,
)
from train_prml_mmgdino_3modal import image_subdomain

DENSE9 = ("person", "animal", "seat", "sign", "bicycle", "car", "light", "garbage can", "uav")
RARE3 = ("boat", "ball", "tricycle")


def apply_postproc(pred: np.ndarray, min_side: float = 0.0, nms_iou: float = 1.0, max_det: int = 100) -> np.ndarray:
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
            same_cls = out[:, 5] == out[i, 5]
            suppressed |= same_cls & (iou_m[i] >= nms_iou)
        out = out[keep_idx]
    return out[:max_det]


def summarize_metrics(m: dict) -> dict:
    pc = m["per_class"]
    dense9 = float(np.mean([pc[c]["mAP50-95"] for c in DENSE9]))
    rare3 = float(np.mean([pc[c]["mAP50-95"] for c in RARE3]))
    return {
        "mAP50-95": round(m["mAP50-95"], 5),
        "mAP50": round(m["mAP50"], 4),
        "mAP75": round(m["mAP75"], 4),
        "dense9": round(dense9, 5),
        "rare3": round(rare3, 5),
    }


@torch.no_grad()
def eval_fold(
    ckpt_path: Path,
    val_list: Path,
    local_cfg: dict | None,
    img_hw: tuple[int, int] = (704, 1280),
    batch_size: int = 4,
    zero_ir: bool = False,
) -> tuple[list[dict], list[dict]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("model") or ck
    arch = ck.get("arch", "rgbir_dual")
    model = build_multimodal_dfine(DEFAULT_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None, arch=arch)
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    val_paths = [Path(ln.strip()) for ln in val_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h_in, w_in = img_hw
    g = int(local_cfg["grid"]) if local_cfg else 0
    fw = float(local_cfg["fw"]) if local_cfg else 0.0
    fh = float(local_cfg["fh"]) if local_cfg else 0.0
    p_rules = local_cfg["params"] if local_cfg else None

    glob_recs, loc_recs = [], []
    for start in range(0, len(val_paths), batch_size):
        chunk = val_paths[start : start + batch_size]
        triplets = [read_three_modal_arrays(p) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        tensors = []
        for rgb, ir, d in triplets:
            t = pack_three_modal_tensor(rgb, ir, d, h_in, w_in)
            if zero_ir:
                t[3:6].zero_()
            tensors.append(t)
        base_preds = predict_batch(model, tensors, shapes, max_det=100, conf_thr=0.001)

        lmaps = [{} for _ in chunk]
        if local_cfg is not None:
            reqs = []
            for bi, ((h, w), base) in enumerate(zip(shapes, base_preds)):
                if max(h, w) <= 1024:
                    continue
                small = _box_area(base, h, w) < p_rules["small_area"]
                rects = _tile_rects(h, w, g, fw, fh)
                for tile in sorted(set(_cell_index(base[small], h, w, g).tolist())):
                    reqs.append((bi, int(tile), rects[int(tile)]))
            for ts in range(0, len(reqs), batch_size):
                sub = reqs[ts : ts + batch_size]
                ct, cs = [], []
                for bi, tile, (x0, y0, x1, y1) in sub:
                    rgb, ir, d = triplets[bi]
                    t = pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d[y0:y1, x0:x1], h_in, w_in)
                    if zero_ir:
                        t[3:6].zero_()
                    ct.append(t)
                    cs.append((y1 - y0, x1 - x0))
                tpreds = predict_batch(model, ct, cs, max_det=100, conf_thr=0.001)
                for (bi, tile, (x0, y0, x1, y1)), boxes in zip(sub, tpreds):
                    h, w = shapes[bi]
                    if len(boxes):
                        boxes = boxes.copy()
                        boxes[:, :4] += [x0, y0, x0, y0]
                        safe = (
                            ((x0 == 0) | (boxes[:, 0] >= x0 + 8))
                            & ((y0 == 0) | (boxes[:, 1] >= y0 + 8))
                            & ((x1 == w) | (boxes[:, 2] <= x1 - 8))
                            & ((y1 == h) | (boxes[:, 3] <= y1 - 8))
                        )
                        boxes = boxes[safe & (_cell_index(boxes, h, w, g) == tile)]
                    lmaps[bi][tile] = boxes

        for p, (h, w), base, lmap in zip(chunk, shapes, base_preds, lmaps):
            cls, xyxy = load_yolo_labels(p, label_dir=None)
            gt_px = xyxy * np.array([w, h, w, h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
            tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001) if len(xyxy) else np.zeros((0,), dtype=bool)
            sub = image_subdomain(p)
            glob_recs.append({"gt": gt_px, "gt_cls": cls, "tiny": tiny, "pred": base, "sub": sub, "stem": p.stem})
            if local_cfg is not None:
                fused = fuse_local_tiles(base, lmap, h, w, g, p_rules, max_det=100) if lmap else base
                loc_recs.append({"gt": gt_px, "gt_cls": cls, "tiny": tiny, "pred": fused, "sub": sub, "stem": p.stem})

    del model
    torch.cuda.empty_cache()
    return glob_recs, loc_recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="Run prefix, e.g. 1211_rgbir_cv5 -> runs/<prefix>_f{0..4}")
    ap.add_argument("--split-dir", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210")
    ap.add_argument("--local-config", type=Path, default=ROOT / "config/infer/local_g3_42x45.json")
    ap.add_argument("--ckpt-name", default="swa.pt", choices=("swa.pt", "best.pt"))
    ap.add_argument("--img-h", type=int, default=704)
    ap.add_argument("--img-w", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    local_cfg = json.loads(args.local_config.read_text(encoding="utf-8"))
    folds = [int(x) for x in args.folds.split(",") if x.strip()]

    all_glob, all_loc, all_rgb_only = [], [], []
    per_fold_report = {}

    for k in folds:
        ckpt = ROOT / "runs" / f"{args.prefix}_f{k}" / "weights" / args.ckpt_name
        val_list = args.split_dir / f"fold_{k}" / "val.txt"
        print(f"--- Evaluating fold_{k} ({ckpt.name}) ---", flush=True)
        g_recs, l_recs = eval_fold(ckpt, val_list, local_cfg=local_cfg, img_hw=(args.img_h, args.img_w), batch_size=args.batch, zero_ir=False)
        r_recs, _ = eval_fold(ckpt, val_list, local_cfg=None, img_hw=(args.img_h, args.img_w), batch_size=args.batch, zero_ir=True)

        mg = compute_metrics(g_recs)
        ml = compute_metrics(l_recs)
        mr = compute_metrics(r_recs)
        per_fold_report[f"fold_{k}"] = {
            "global": summarize_metrics(mg),
            "local": summarize_metrics(ml),
            "rgb_only_global": summarize_metrics(mr),
            "ir_gain_global": round(mg["mAP50-95"] - mr["mAP50-95"], 5),
        }
        print(
            f"  fold_{k} | global={mg['mAP50-95']:.5f} (dense9={per_fold_report[f'fold_{k}']['global']['dense9']:.5f}) "
            f"| local={ml['mAP50-95']:.5f} | rgb_only={mr['mAP50-95']:.5f} (IR_gain={mg['mAP50-95']-mr['mAP50-95']:+.5f})",
            flush=True,
        )
        all_glob.extend(g_recs)
        all_loc.extend(l_recs)
        all_rgb_only.extend(r_recs)

    # Pooled 2,000-image OOF metrics
    oof_glob = compute_metrics(all_glob)
    oof_loc = compute_metrics(all_loc)
    oof_rgb = compute_metrics(all_rgb_only)

    fold_g_vals = [per_fold_report[f"fold_{k}"]["global"]["mAP50-95"] for k in folds]
    fold_l_vals = [per_fold_report[f"fold_{k}"]["local"]["mAP50-95"] for k in folds]
    fold_r_vals = [per_fold_report[f"fold_{k}"]["rgb_only_global"]["mAP50-95"] for k in folds]

    sub_report = {}
    for sub in ("jpg", "png_6dig", "png_clip"):
        sg = [r for r in all_glob if r["sub"] == sub]
        sl = [r for r in all_loc if r["sub"] == sub]
        sr = [r for r in all_rgb_only if r["sub"] == sub]
        if sg:
            sub_report[sub] = {
                "n": len(sg),
                "global": round(compute_metrics(sg)["mAP50-95"], 5),
                "local": round(compute_metrics(sl)["mAP50-95"], 5),
                "rgb_only": round(compute_metrics(sr)["mAP50-95"], 5),
            }

    # Zero-cost post-processing sweep on pooled 2,000 OOF local predictions
    pp_sweep = []
    for min_side in (0, 10, 12, 14):
        for nms_iou in (1.0, 0.90, 0.85, 0.80, 0.75):
            if min_side > 0 and nms_iou not in (1.0, 0.85):
                continue
            p_recs = [{**r, "pred": apply_postproc(r["pred"], min_side=min_side, nms_iou=nms_iou)} for r in all_loc]
            pm = compute_metrics(p_recs)
            pp_sweep.append({"min_side": min_side, "nms_iou": nms_iou, **summarize_metrics(pm)})

    summary = {
        "prefix": args.prefix,
        "ckpt_name": args.ckpt_name,
        "n_images": len(all_glob),
        "elapsed_sec": round(monotonic() - t0, 1),
        "fold_mean_std": {
            "global": [round(float(np.mean(fold_g_vals)), 5), round(float(np.std(fold_g_vals)), 5)],
            "local": [round(float(np.mean(fold_l_vals)), 5), round(float(np.std(fold_l_vals)), 5)],
            "rgb_only": [round(float(np.mean(fold_r_vals)), 5), round(float(np.std(fold_r_vals)), 5)],
        },
        "per_fold": per_fold_report,
        "oof_pooled": {
            "global": summarize_metrics(oof_glob),
            "local": summarize_metrics(oof_loc),
            "rgb_only_global": summarize_metrics(oof_rgb),
            "ir_gain_pooled_global": round(oof_glob["mAP50-95"] - oof_rgb["mAP50-95"], 5),
        },
        "subdomains": sub_report,
        "per_class_oof_local": {c: oof_loc["per_class"][c] for c in CLASS_NAMES},
        "per_class_oof_global": {c: oof_glob["per_class"][c] for c in CLASS_NAMES},
        "per_class_oof_rgb_only": {c: oof_rgb["per_class"][c] for c in CLASS_NAMES},
        "postproc_sweep_local": pp_sweep,
    }
    (args.out_dir / f"oof_summary_{args.ckpt_name.replace('.pt', '')}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n================ POOLED 2,000-IMAGE OOF SUMMARY ================", flush=True)
    print(f"Folds Mean +/- Std | global={summary['fold_mean_std']['global']} | local={summary['fold_mean_std']['local']} | rgb_only={summary['fold_mean_std']['rgb_only']}", flush=True)
    print(f"OOF Global         | {summary['oof_pooled']['global']}", flush=True)
    print(f"OOF Local          | {summary['oof_pooled']['local']}", flush=True)
    print(f"OOF RGB-only (G)   | {summary['oof_pooled']['rgb_only_global']} | IR_gain={summary['oof_pooled']['ir_gain_pooled_global']:+.5f}", flush=True)
    print(f"Subdomains         | {sub_report}", flush=True)
    print("\nPer-class OOF (2,000 imgs): RGB-only(G) vs Full(G) vs Full(Local)", flush=True)
    for c in CLASS_NAMES:
        cr = oof_rgb["per_class"][c]["mAP50-95"]
        cg = oof_glob["per_class"][c]["mAP50-95"]
        cl = oof_loc["per_class"][c]["mAP50-95"]
        inst = oof_loc["per_class"][c]["instances"]
        print(f"  {c:12s} (n={inst:4d}) | rgb={cr:.4f} -> full_G={cg:.4f} ({cg-cr:+.4f}) -> full_L={cl:.4f}", flush=True)
    print("\nPost-processing sweep on 2,000 OOF Local:", flush=True)
    for row in pp_sweep:
        print(f"  min_side>={row['min_side']:2d}px nms={row['nms_iou']:.2f} | ALL={row['mAP50-95']:.5f} (dense9={row['dense9']:.5f}, rare3={row['rare3']:.5f})", flush=True)


if __name__ == "__main__":
    main()
