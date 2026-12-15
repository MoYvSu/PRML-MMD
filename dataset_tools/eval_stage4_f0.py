"""Evaluate Stage 4 candidates on unseen fold_0 (400 imgs) against our 3-family benchmark (0.58697):
  1. 1215_rtdetr101_rgbir_f0 (4th orthogonal backbone: ResNet-101vd CNN)
  2. 1215_deimv2_pseudo_f0   (DEIMv2-DINOv3-X with 3-family Test1000 consensus pseudo-labels)
Outputs runs/1215_stage4_oof/stage4_f0_benchmark.json and prints the winning candidate to scale to 5-fold.
"""

import argparse
import json
from pathlib import Path
import pickle
from time import monotonic

import numpy as np
import torch

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import DENSE9, RARE3, summarize, wbf_weighted
from dataset_tools.eval_cross_arch_deimv2_f0 import infer_deimv2_views
from prml.multimodal_dfine import read_three_modal_arrays
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    _box_area,
    _cell_index,
    _tile_rects,
    apply_export_postproc,
    compute_metrics,
    fuse_local_tiles,
    load_yolo_labels,
    pack_three_modal_tensor,
    predict_batch,
)
from train_prml_mmgdino_3modal import image_subdomain
from train_prml_rtdetr_rgbir import DEFAULT_RTDETR_WEIGHTS, build_multimodal_rtdetr


@torch.no_grad()
def infer_rtdetr_views(ckpt_path: Path, img_paths: list[Path], local_cfg: dict, batch_size: int = 6) -> list[dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck
    model = build_multimodal_rtdetr(DEFAULT_RTDETR_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None)
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    g = int(local_cfg["grid"])
    fw, fh = float(local_cfg["fw"]), float(local_cfg["fh"])
    p_rules = local_cfg["params"]
    edge_margin = 8
    out_recs = []
    t0 = monotonic()

    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        triplets = [read_three_modal_arrays(p, include_raw_int=False) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        tensors = [pack_three_modal_tensor(*t, 704, 1280) for t in triplets]
        orig_g = predict_batch(model, tensors, shapes, max_det=200, conf_thr=0.001)

        lmaps = [{} for _ in chunk]
        reqs = []
        for bi, ((h, w), base) in enumerate(zip(shapes, orig_g)):
            if max(h, w) <= 1024:
                continue
            b100 = base[:100]
            small = _box_area(b100, h, w) < p_rules["small_area"]
            rects = _tile_rects(h, w, g, fw, fh)
            for tile in sorted(set(_cell_index(b100[small], h, w, g).tolist())):
                reqs.append((bi, int(tile), rects[int(tile)]))

        for ts in range(0, len(reqs), batch_size):
            sub = reqs[ts : ts + batch_size]
            ct, cs = [], []
            for bi, _, (x0, y0, x1, y1) in sub:
                rgb, ir, d = triplets[bi]
                ct.append(pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d[y0:y1, x0:x1], 704, 1280))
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

        for p, (h, w), og, lmap in zip(chunk, shapes, orig_g, lmaps):
            cls, xyxy = load_yolo_labels(p, label_dir=None)
            gt_px = xyxy * np.array([w, h, w, h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
            tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001) if len(xyxy) else np.zeros((0,), dtype=bool)
            out_recs.append({"hw": (h, w), "orig_g": og, "lmap": lmap, "gt": gt_px, "gt_cls": cls, "tiny": tiny, "sub": image_subdomain(p)})

    print(f"  Inferred RT-DETR-R101 {ckpt_path.parent.parent.name}: 400 imgs ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return out_recs


def _resolve_ckpt(preferred: Path, label: str) -> Path | None:
    if preferred.is_file():
        return preferred
    if preferred.name == "swa.pt":
        alt = preferred.with_name("best.pt")
        if alt.is_file():
            print(f"[WARN] {label}: {preferred.name} not found, falling back to {alt.name} (note val selection bias).", flush=True)
            return alt
    print(f"[SKIP] {label}: checkpoint not found at {preferred}", flush=True)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtdetr-ckpt", type=Path, default=ROOT / "runs/1215_rtdetr101_rgbir_f0/weights/swa.pt")
    ap.add_argument("--pseudo-ckpt", type=Path, default=ROOT / "runs/1215_deimv2_pseudo_f0/weights/swa.pt")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()

    local_cfg = json.loads((ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8"))
    val_paths = [Path(ln.strip()) for ln in (ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt").read_text().splitlines() if ln.strip()]
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]

    with open(ROOT / "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl", "rb") as f:
        r_coco = pickle.load(f)[0]
    with open(ROOT / "runs/1213_obj365_rgbir_oof/oof_cache_swa_k200.pkl", "rb") as f:
        r_o365 = pickle.load(f)[0]
    with open(ROOT / "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl", "rb") as f:
        r_deim = pickle.load(f)[0]

    def make_loc(recs):
        return [(fuse_local_tiles(r["orig_g"][:200], r["lmap"], r["hw"][0], r["hw"][1], g, p_rules, max_det=200) if r["lmap"] else r["orig_g"][:200]) for r in recs]

    lc, lo, ld = make_loc(r_coco), make_loc(r_o365), make_loc(r_deim)

    def ev(preds):
        recs = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(p, 12.0, 0.85, 100), "sub": r["sub"]} for r, p in zip(r_coco, preds)]
        m = compute_metrics(recs)
        return m, summarize(m)

    _, s_3fam = ev([wbf_weighted([a, b, c], [1.0, 1.0, 1.25], iou_thr=0.65, max_det=200) for a, b, c in zip(lc, lo, ld)])
    print(f"=== STAGE 4 BENCHMARK vs 3-FAMILY BASELINE ({s_3fam}) ===", flush=True)

    res = {"baseline_3family_f0": s_3fam}

    rt_ckpt = _resolve_ckpt(args.rtdetr_ckpt, "RT-DETR-R101vd")
    if rt_ckpt is not None:
        r_rt = infer_rtdetr_views(rt_ckpt, val_paths, local_cfg, batch_size=args.batch)
        lr = make_loc(r_rt)
        _, s_rt = ev([p[:100] for p in lr])
        res["rtdetr101_f0"] = {"ckpt": str(rt_ckpt), **s_rt}
        print(f"  [RT-DETR-R101vd f0 alone ] {s_rt}", flush=True)
        for wrt in (0.2, 0.4, 0.6, 0.85):
            _, s4 = ev([wbf_weighted([a, b, c, d], [1.0, 1.0, 1.25, wrt], iou_thr=0.65, max_det=200) for a, b, c, d in zip(lc, lo, ld, lr)])
            g4 = round(s4["mAP50-95"] - s_3fam["mAP50-95"], 5)
            res[f"4fam_plus_rtdetr_{wrt}"] = {**s4, "gain_vs_3fam": g4}
            print(f"  [4-Fam + RT-DETR({wrt:.2f}) ] {s4} | gain_vs_3fam={g4:+.5f}", flush=True)

    ps_ckpt = _resolve_ckpt(args.pseudo_ckpt, "DEIMv2-Pseudo")
    if ps_ckpt is not None:
        r_ps = infer_deimv2_views(ps_ckpt, val_paths, local_cfg, batch_size=args.batch, cand_k=200)
        lp = make_loc(r_ps)
        _, s_ps = ev([p[:100] for p in lp])
        res["deimv2_pseudo_f0"] = {"ckpt": str(ps_ckpt), **s_ps}
        print(f"  [DEIMv2-Pseudo f0 alone  ] {s_ps}", flush=True)
        _, s_rep = ev([wbf_weighted([a, b, p], [1.0, 1.0, 1.25], iou_thr=0.65, max_det=200) for a, b, p in zip(lc, lo, lp)])
        _, s_add = ev([wbf_weighted([a, b, c, p], [1.0, 1.0, 1.0, 1.0], iou_thr=0.65, max_det=200) for a, b, c, p in zip(lc, lo, ld, lp)])
        res["3fam_replace_deim_pseudo"] = {**s_rep, "gain_vs_3fam": round(s_rep["mAP50-95"] - s_3fam["mAP50-95"], 5)}
        res["4mod_add_deim_pseudo"] = {**s_add, "gain_vs_3fam": round(s_add["mAP50-95"] - s_3fam["mAP50-95"], 5)}
        print(f"  [3-Fam (replace DEIM-ps) ] {s_rep} | gain={res['3fam_replace_deim_pseudo']['gain_vs_3fam']:+.5f}", flush=True)
        print(f"  [Add DEIM-pseudo to 3Fam ] {s_add} | gain={res['4mod_add_deim_pseudo']['gain_vs_3fam']:+.5f}", flush=True)

    out_p = ROOT / "runs/1215_rtdetr101_rgbir_oof/stage4_f0_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
