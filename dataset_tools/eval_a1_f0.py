"""Apples-to-apples fold_0 evaluation for Phase A1 (arch="rgbir_cross_v3"):
  1. Single-model comparison (swa.pt, Local+PP) vs 1213_obj365_rgbir_f0 (arch="rgbir_dual_v2")
  2. Exact 1-family drop-in replacement inside the 0.612 3-family ensemble:
     5x(obj2coco) + 5x(A1 replacing obj365) + 5x(DEIMv2) -> evaluated on fold_0 (400 unseen imgs)
     using the exact same (1.0, 1.0, 1.25, iou=0.65) formula.
"""

import argparse
import json
from pathlib import Path
import pickle

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import DENSE9, RARE3, infer_fold_views, summarize, wbf_weighted
from train_prml_dfine_3modal import CLASS_NAMES, apply_export_postproc, compute_metrics, fuse_local_tiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/1215_obj365_crossv3_f0/weights/swa.pt")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/1215_obj365_crossv3_f0/a1_f0_benchmark.json")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()

    local_cfg = json.loads((ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8"))
    val_paths = [
        Path(ln.strip())
        for ln in (ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt").read_text().splitlines()
        if ln.strip()
    ]
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]

    with open(ROOT / "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl", "rb") as f:
        r_coco = pickle.load(f)[0]
    with open(ROOT / "runs/1213_obj365_rgbir_oof/oof_cache_swa_k200.pkl", "rb") as f:
        r_o365 = pickle.load(f)[0]
    with open(ROOT / "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl", "rb") as f:
        r_deim = pickle.load(f)[0]

    r_a1 = infer_fold_views(args.ckpt, val_paths, local_cfg, img_hw=(704, 1280), batch_size=args.batch, cand_k=200, with_gt=True)

    def make_loc(recs):
        return [
            (fuse_local_tiles(r["orig_g"][:200], r["lmap"], r["hw"][0], r["hw"][1], g, p_rules, max_det=200) if r["lmap"] else r["orig_g"][:200])
            for r in recs
        ]

    lc, lo, ld, la1 = make_loc(r_coco), make_loc(r_o365), make_loc(r_deim), make_loc(r_a1)

    def ev(preds):
        recs = [
            {"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(p, 12.0, 0.85, 100), "sub": r["sub"]}
            for r, p in zip(r_coco, preds)
        ]
        m = compute_metrics(recs)
        return m, summarize(m)

    m_o365, s_o365 = ev([p[:100] for p in lo])
    m_a1, s_a1 = ev([p[:100] for p in la1])
    m_3base, s_3base = ev([wbf_weighted([a, b, c], [1.0, 1.0, 1.25], iou_thr=0.65, max_det=200) for a, b, c in zip(lc, lo, ld)])
    m_3rep, s_3rep = ev([wbf_weighted([a, b, c], [1.0, 1.0, 1.25], iou_thr=0.65, max_det=200) for a, b, c in zip(lc, la1, ld)])

    single_diff = round(s_a1["mAP50-95"] - s_o365["mAP50-95"], 5)
    replace_diff = round(s_3rep["mAP50-95"] - s_3base["mAP50-95"], 5)

    print("\n=== PHASE A1 APPLES-TO-APPLES FOLD_0 BENCHMARK (swa.pt, Local+PP) ===", flush=True)
    print(f"  [Single Baseline obj365_v2 ] {s_o365}", flush=True)
    print(f"  [Single Phase A1 cross_v3  ] {s_a1} | diff={single_diff:+.5f} (d9={s_a1['dense9']-s_o365['dense9']:+.5f}, r3={s_a1['rare3']-s_o365['rare3']:+.5f}, m75={s_a1['mAP75']-s_o365['mAP75']:+.4f})", flush=True)
    print(f"  [3-Fam Baseline (0.612)    ] {s_3base}", flush=True)
    print(f"  [3-Fam Drop-In Replace A1  ] {s_3rep} | diff={replace_diff:+.5f} (d9={s_3rep['dense9']-s_3base['dense9']:+.5f}, r3={s_3rep['rare3']-s_3base['rare3']:+.5f}, m75={s_3rep['mAP75']-s_3base['mAP75']:+.4f})", flush=True)
    print("\nPer-class Single-Model (obj365_v2 -> A1_cross_v3):", flush=True)
    per_cls = {}
    for c in CLASS_NAMES:
        v0 = m_o365["per_class"][c]["mAP50-95"]
        v1 = m_a1["per_class"][c]["mAP50-95"]
        per_cls[c] = {"baseline": round(v0, 4), "a1": round(v1, 4), "diff": round(v1 - v0, 4)}
        print(f"  {c:12s}: {v0:.4f} -> {v1:.4f} ({v1-v0:+.4f})", flush=True)

    out = {
        "single_baseline_obj365_v2": s_o365,
        "single_a1_cross_v3": s_a1,
        "single_diff": single_diff,
        "three_fam_baseline": s_3base,
        "three_fam_dropin_replace_a1": s_3rep,
        "three_fam_replace_diff": replace_diff,
        "per_class_single": per_cls,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
