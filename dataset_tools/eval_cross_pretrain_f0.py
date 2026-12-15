"""Evaluate 1213_obj365_rgbir_f0 vs 1211_rgbir_cv5_f0 (obj2coco) and their cross-pretraining WBF on unseen fold_0 (400 imgs).
Outputs a JSON summary and exits 0 if auto-gate passes (or writes gate_passed=true/false for the shell chain).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from multimodal_config import ROOT
from prml.multimodal_dfine import build_multimodal_dfine, read_three_modal_arrays
from dataset_tools.stage1_oof_cache_and_export import (
    DENSE9,
    RARE3,
    infer_fold_views,
    summarize,
    wbf_weighted,
)
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    apply_export_postproc,
    compute_metrics,
    fuse_local_tiles,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj365-ckpt", type=Path, default=ROOT / "runs/1213_obj365_rgbir_f0/weights/swa.pt")
    ap.add_argument("--obj2coco-ckpt", type=Path, default=ROOT / "runs/1211_rgbir_cv5_f0/weights/swa.pt")
    ap.add_argument("--val-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/1213_obj365_rgbir_f0/cross_pretrain_f0.json")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()

    local_cfg = json.loads((ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8"))
    val_paths = [Path(ln.strip()) for ln in args.val_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]

    print("=== [CROSS-PRETRAIN F0] Inferring obj2coco fold_0 (swa.pt) ===", flush=True)
    recs_coco = infer_fold_views(args.obj2coco_ckpt, val_paths, local_cfg, img_hw=(704, 1280), batch_size=args.batch, cand_k=200, with_gt=True)
    print("=== [CROSS-PRETRAIN F0] Inferring obj365 fold_0 (swa.pt) ===", flush=True)
    recs_o365 = infer_fold_views(args.obj365_ckpt, val_paths, local_cfg, img_hw=(704, 1280), batch_size=args.batch, cand_k=200, with_gt=True)

    def make_local(recs):
        out = []
        for r in recs:
            h, w = r["hw"]
            loc = fuse_local_tiles(r["orig_g"][:200], r["lmap"], h, w, g, p_rules, max_det=200) if r["lmap"] else r["orig_g"][:200]
            out.append(loc)
        return out

    loc_coco = make_local(recs_coco)
    loc_o365 = make_local(recs_o365)

    def eval_preds(preds_list):
        ev_recs = []
        for r, pr in zip(recs_coco, preds_list):
            pr_pp = apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100)
            ev_recs.append({"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": pr_pp, "sub": r["sub"]})
        m = compute_metrics(ev_recs)
        return m, summarize(m)

    m_coco, s_coco = eval_preds([p[:100] for p in loc_coco])
    m_o365, s_o365 = eval_preds([p[:100] for p in loc_o365])

    print(f"\n  [obj2coco f0 Local+PP] {s_coco}", flush=True)
    print(f"  [obj365   f0 Local+PP] {s_o365}", flush=True)

    blends = {}
    best_blend_map = -1.0
    for w_o365 in (0.5, 0.75, 1.0, 1.25):
        fused = [wbf_weighted([a, b], weights=[1.0, w_o365], iou_thr=0.60, max_det=200) for a, b in zip(loc_coco, loc_o365)]
        _, sb = eval_preds(fused)
        diff = round(sb["mAP50-95"] - s_coco["mAP50-95"], 5)
        blends[f"w_{w_o365}"] = {**sb, "gain_vs_coco": diff}
        print(f"  [WBF coco(1.0) + obj365({w_o365:.2f})] {sb} | gain={diff:+.5f}", flush=True)
        if sb["mAP50-95"] > best_blend_map:
            best_blend_map = sb["mAP50-95"]

    # Also test 4-view flat HFlip WBF (coco orig_loc + coco hflip + o365 orig_loc + o365 hflip)
    fused_4v = [
        wbf_weighted([lc, rc["hflip_g"], lo, ro["hflip_g"]], weights=[1.0, 0.8, 1.0, 0.8], iou_thr=0.60, max_det=200)
        for lc, rc, lo, ro in zip(loc_coco, recs_coco, loc_o365, recs_o365)
    ]
    _, s_4v = eval_preds(fused_4v)
    blends["flat_4view_hflip"] = {**s_4v, "gain_vs_coco": round(s_4v["mAP50-95"] - s_coco["mAP50-95"], 5)}
    print(f"  [WBF 4-view + HFlip        ] {s_4v} | gain={s_4v['mAP50-95'] - s_coco['mAP50-95']:+.5f}", flush=True)

    # Check IR health from modality_ablation.json
    ab_path = args.obj365_ckpt.parent.parent / "modality_ablation.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.is_file() else {}
    ir_only_map = float(ab.get("ir_only", {}).get("mAP50-95", 0.0))
    best_gain = round(best_blend_map - s_coco["mAP50-95"], 5)

    # Auto-gate for chaining folds 1..4
    gate_passed = (s_o365["mAP50-95"] >= 0.545) and (ir_only_map >= 0.25) and (best_gain >= 0.003)

    per_cls_cmp = {}
    for c in CLASS_NAMES:
        c1 = m_coco["per_class"][c]["mAP50-95"]
        c2 = m_o365["per_class"][c]["mAP50-95"]
        per_cls_cmp[c] = {"obj2coco": c1, "obj365": c2, "diff": round(c2 - c1, 4)}
        print(f"    cls {c:12s}: coco={c1:.4f} | obj365={c2:.4f} ({c2-c1:+.4f})", flush=True)

    summary = {
        "obj2coco_f0": s_coco,
        "obj365_f0": s_o365,
        "obj365_ir_only": ir_only_map,
        "blends": blends,
        "best_blend_gain_vs_coco": best_gain,
        "gate_passed": gate_passed,
        "per_class": per_cls_cmp,
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== GATE_PASSED={gate_passed} (obj365={s_o365['mAP50-95']:.5f}, ir_only={ir_only_map:.4f}, blend_gain={best_gain:+.5f}) ===", flush=True)
    sys.exit(0 if gate_passed else 2)


if __name__ == "__main__":
    main()
