"""Level 2 5-Fold (2,000-Image Unseen OOF) Apples-to-Apples Benchmark for Phase A1 (rgbir_cross_v3):
  1. Single-Family 2,000-img OOF: 1215_obj365_crossv3 vs 1213_obj365_rgbir (0.54469)
  2. Exact 1-Family Drop-In Replacement inside the 0.612 3-Family ensemble:
     (obj2coco + A1_cross_v3 + DEIMv2) vs (obj2coco + obj365_v2 + DEIMv2) (0.57322)
     under exact same weights (1.0, 1.0, 1.25), wbf_iou=0.65, and model count (15 models).
  3. Checks strict >=4/5 fold win gate on both single-family and 3-family drop-in replacement.
"""

import argparse
import json
from pathlib import Path
import pickle

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from dataset_tools.export_3family_wbf import build_local_dict, ensure_oof_cache, eval_3fam_oof
from train_prml_dfine_3modal import CLASS_NAMES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="1215_obj365_crossv3")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    local_cfg = json.loads((ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8"))

    c_coco = ensure_oof_cache("1211_rgbir_cv5", ROOT / "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=False, batch_size=args.batch)
    c_o365 = ensure_oof_cache("1213_obj365_rgbir", ROOT / "runs/1213_obj365_rgbir_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=False, batch_size=args.batch)
    c_deim = ensure_oof_cache("1214_deimv2_rgbir", ROOT / "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=True, batch_size=args.batch)
    c_a1 = ensure_oof_cache(args.prefix, ROOT / f"runs/{args.prefix}_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=False, batch_size=args.batch)

    l_coco = build_local_dict(c_coco, local_cfg, pre_k=200)
    l_o365 = build_local_dict(c_o365, local_cfg, pre_k=200)
    l_deim = build_local_dict(c_deim, local_cfg, pre_k=200)
    l_a1 = build_local_dict(c_a1, local_cfg, pre_k=200)

    # 1. Single-family 2,000-img OOF comparison
    s_o365, pf_o365, m_o365 = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, (0.0, 1.0, 0.0), 0.60)
    s_a1, pf_a1, m_a1 = eval_3fam_oof(c_coco, l_coco, l_a1, l_deim, (0.0, 1.0, 0.0), 0.60)
    single_wins = sum(1 for k in range(5) if pf_a1[k] > pf_o365[k])
    single_diff = round(s_a1["mAP50-95"] - s_o365["mAP50-95"], 5)

    # 2. Exact 1-family drop-in replacement inside 0.612 3-family ensemble
    s_3base, pf_3base, m_3base = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, (1.0, 1.0, 1.25), 0.65)
    s_3rep, pf_3rep, m_3rep = eval_3fam_oof(c_coco, l_coco, l_a1, l_deim, (1.0, 1.0, 1.25), 0.65)
    rep_wins = sum(1 for k in range(5) if pf_3rep[k] > pf_3base[k])
    rep_diff = round(s_3rep["mAP50-95"] - s_3base["mAP50-95"], 5)

    # Also check slightly higher weight on A1 (1.0, 1.15, 1.25) & wbf_iou=0.60/0.65
    sweep = []
    for ws, iou_t in [((1.0, 1.0, 1.25), 0.60), ((1.0, 1.0, 1.25), 0.65), ((1.0, 1.15, 1.25), 0.65), ((1.0, 1.25, 1.25), 0.65)]:
        sw, pfw, _ = eval_3fam_oof(c_coco, l_coco, l_a1, l_deim, ws, iou_t)
        wn = sum(1 for k in range(5) if pfw[k] > pf_3base[k])
        sweep.append({"weights": list(ws), "wbf_iou": iou_t, "oof": sw, "folds": pfw, "wins_vs_3base": wn, "diff": round(sw["mAP50-95"] - s_3base["mAP50-95"], 5)})

    per_cls_single = {
        c: {
            "obj365_v2": round(m_o365["per_class"][c]["mAP50-95"], 4),
            "a1_cross_v3": round(m_a1["per_class"][c]["mAP50-95"], 4),
            "diff": round(m_a1["per_class"][c]["mAP50-95"] - m_o365["per_class"][c]["mAP50-95"], 4),
        }
        for c in CLASS_NAMES
    }
    per_cls_3fam = {
        c: {
            "3fam_base": round(m_3base["per_class"][c]["mAP50-95"], 4),
            "3fam_a1_replace": round(m_3rep["per_class"][c]["mAP50-95"], 4),
            "diff": round(m_3rep["per_class"][c]["mAP50-95"] - m_3base["per_class"][c]["mAP50-95"], 4),
        }
        for c in CLASS_NAMES
    }

    print("\n================ LEVEL 2: 2,000-IMAGE 5-FOLD OOF BENCHMARK ================", flush=True)
    print(f"Single Baseline obj365_v2 : {s_o365} | folds={pf_o365}", flush=True)
    print(f"Single Phase A1 cross_v3  : {s_a1} | folds={pf_a1} | diff={single_diff:+.5f} | wins={single_wins}/5", flush=True)
    print(f"3-Fam Baseline (0.612)    : {s_3base} | folds={pf_3base}", flush=True)
    print(f"3-Fam Drop-In Replace A1  : {s_3rep} | folds={pf_3rep} | diff={rep_diff:+.5f} | wins={rep_wins}/5", flush=True)
    print("\nPer-class 2,000-img OOF (Single: obj365_v2 -> A1_cross_v3 | 3-Fam Replace delta):", flush=True)
    for c in CLASS_NAMES:
        ps = per_cls_single[c]
        p3 = per_cls_3fam[c]
        print(f"  {c:12s} | Single: {ps['obj365_v2']:.4f} -> {ps['a1_cross_v3']:.4f} ({ps['diff']:+.4f}) | 3-Fam: {p3['3fam_base']:.4f} -> {p3['3fam_a1_replace']:.4f} ({p3['diff']:+.4f})", flush=True)
    print("\nDrop-in weight/IoU check:", flush=True)
    for row in sweep:
        print(f"  w={row['weights']} iou={row['wbf_iou']:.2f} | OOF={row['oof']['mAP50-95']:.5f} (diff={row['diff']:+.5f}, d9={row['oof']['dense9']:.5f}, r3={row['oof']['rare3']:.5f}, m75={row['oof']['mAP75']:.4f}) | wins={row['wins_vs_3base']}/5", flush=True)

    gate_passed = (single_diff > 0 and single_wins >= 4) or (rep_diff > 0 and rep_wins >= 4)
    print(f"\n=== LEVEL2_GATE_PASSED={gate_passed} (single={single_diff:+.5f} {single_wins}/5, 3fam_replace={rep_diff:+.5f} {rep_wins}/5) ===", flush=True)

    out_path = ROOT / f"runs/{args.prefix}_oof/a1_cv5_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "single_baseline_obj365_v2": {"oof": s_o365, "folds": pf_o365},
                "single_a1_cross_v3": {"oof": s_a1, "folds": pf_a1, "diff": single_diff, "wins": single_wins},
                "three_fam_baseline": {"oof": s_3base, "folds": pf_3base},
                "three_fam_dropin_replace_a1": {"oof": s_3rep, "folds": pf_3rep, "diff": rep_diff, "wins": rep_wins},
                "dropin_sweep": sweep,
                "per_class_single": per_cls_single,
                "per_class_3fam": per_cls_3fam,
                "level2_gate_passed": gate_passed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
