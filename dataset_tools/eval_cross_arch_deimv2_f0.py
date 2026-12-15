"""Evaluate 3-family fold_0 cross-architecture WBF:
  1. D-FINE-XLarge-obj2coco (HGNetv2-X CNN)
  2. D-FINE-XLarge-obj365   (HGNetv2-X CNN, Objects365 12/12)
  3. DEIMv2-DINOv3-X        (Meta DINOv3-ViT + STA, true ViT!)

Checks whether adding DEIMv2-DINOv3-X significantly lifts the 2-family (obj2coco + obj365) ensemble on 400 unseen fold_0 imgs.
"""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from multimodal_config import ROOT
from prml.multimodal_dfine import read_three_modal_arrays
from dataset_tools.stage1_oof_cache_and_export import (
    DENSE9,
    RARE3,
    flip_boxes_x,
    infer_fold_views,
    summarize,
    wbf_weighted,
)
from train_prml_deimv2_rgbir import DEFAULT_DEIMV2_WEIGHTS, build_multimodal_deimv2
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


@torch.no_grad()
def infer_deimv2_views(
    ckpt_path: Path,
    img_paths: list[Path],
    local_cfg: dict,
    img_hw: tuple[int, int] = (704, 1280),
    batch_size: int = 6,
    cand_k: int = 200,
) -> list[dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck
    model = build_multimodal_deimv2(DEFAULT_DEIMV2_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None)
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
        flip_raw = predict_batch(model, [torch.flip(t, dims=[-1]) for t in tensors], shapes, max_det=cand_k, conf_thr=0.001)
        hflip_g = [flip_boxes_x(b, w) for b, (_, w) in zip(flip_raw, shapes)]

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
            cls, xyxy = load_yolo_labels(p, label_dir=None)
            gt_px = xyxy * np.array([w, h, w, h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
            tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001) if len(xyxy) else np.zeros((0,), dtype=bool)
            out_recs.append({
                "stem": p.stem, "ext": p.suffix.lower(), "sub": image_subdomain(p), "hw": (h, w),
                "orig_g": og.astype(np.float32), "hflip_g": hg.astype(np.float32), "lmap": lmap,
                "gt": gt_px, "gt_cls": cls, "tiny": tiny,
            })

    print(f"  Inferred DEIMv2 {ckpt_path.parent.parent.name}/{ckpt_path.name}: {len(img_paths)} imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return out_recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deimv2-ckpt", type=Path, default=ROOT / "runs/1214_deimv2_rgbir_f0/weights/swa.pt")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/1214_deimv2_rgbir_f0/cross_arch_f0.json")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()

    local_cfg = json.loads((ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8"))
    val_paths = [Path(ln.strip()) for ln in (ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt").read_text().splitlines() if ln.strip()]
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]

    r_coco = infer_fold_views(ROOT / "runs/1211_rgbir_cv5_f0/weights/swa.pt", val_paths, local_cfg, batch_size=args.batch, cand_k=200, with_gt=True)
    r_o365 = infer_fold_views(ROOT / "runs/1213_obj365_rgbir_f0/weights/swa.pt", val_paths, local_cfg, batch_size=args.batch, cand_k=200, with_gt=True)
    r_deim = infer_deimv2_views(args.deimv2_ckpt, val_paths, local_cfg, batch_size=args.batch, cand_k=200)

    def make_loc(recs):
        return [
            (fuse_local_tiles(r["orig_g"][:200], r["lmap"], r["hw"][0], r["hw"][1], g, p_rules, max_det=200) if r["lmap"] else r["orig_g"][:200])
            for r in recs
        ]

    lc, lo, ld = make_loc(r_coco), make_loc(r_o365), make_loc(r_deim)

    def ev(preds):
        recs = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(p, 12.0, 0.85, 100), "sub": r["sub"]} for r, p in zip(r_coco, preds)]
        m = compute_metrics(recs)
        return m, summarize(m)

    _, s_coco = ev([p[:100] for p in lc])
    _, s_o365 = ev([p[:100] for p in lo])
    m_deim, s_deim = ev([p[:100] for p in ld])
    _, s_2fam = ev([wbf_weighted([a, b], [1.0, 1.0], iou_thr=0.60, max_det=200) for a, b in zip(lc, lo)])

    print(f"\n=== 3-FAMILY CROSS-ARCH BENCHMARK (fold_0, 400 unseen imgs) ===", flush=True)
    print(f"  [D-FINE obj2coco      ] {s_coco}", flush=True)
    print(f"  [D-FINE obj365        ] {s_o365}", flush=True)
    print(f"  [DEIMv2-DINOv3-X (ViT)] {s_deim}", flush=True)
    print(f"  [2-Fam (coco + obj365)] {s_2fam}", flush=True)

    blends = {}
    best_3fam = -1.0
    for wd in (0.5, 0.75, 1.0, 1.25):
        fused = [wbf_weighted([a, b, c], [1.0, 1.0, wd], iou_thr=0.60, max_det=200) for a, b, c in zip(lc, lo, ld)]
        _, sb = ev(fused)
        gain_vs_2fam = round(sb["mAP50-95"] - s_2fam["mAP50-95"], 5)
        blends[f"w_deim_{wd}"] = {**sb, "gain_vs_2fam": gain_vs_2fam}
        print(f"  [3-Fam + DEIMv2({wd:.2f}) ] {sb} | gain_vs_2fam={gain_vs_2fam:+.5f}", flush=True)
        best_3fam = max(best_3fam, sb["mAP50-95"])

    ab_p = args.deimv2_ckpt.parent.parent / "modality_ablation.json"
    ab = json.loads(ab_p.read_text()) if ab_p.is_file() else {}
    ir_gain = float(ab.get("full", {}).get("mAP50-95", 0.0)) - float(ab.get("rgb_only", {}).get("mAP50-95", 0.0))
    gain = round(best_3fam - s_2fam["mAP50-95"], 5)
    gate = (s_deim["mAP50-95"] >= 0.520) and (ir_gain > 0.002) and (gain >= 0.003)

    summary = {
        "dfine_obj2coco_f0": s_coco,
        "dfine_obj365_f0": s_o365,
        "deimv2_dinov3_f0": s_deim,
        "deimv2_ir_gain": round(ir_gain, 5),
        "two_family_f0": s_2fam,
        "three_family_blends": blends,
        "best_gain_vs_2fam": gain,
        "gate_passed": gate,
        "deimv2_per_class": {c: m_deim["per_class"][c]["mAP50-95"] for c in CLASS_NAMES},
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DEIMv2 GATE_PASSED={gate} (deim={s_deim['mAP50-95']:.5f}, ir_gain={ir_gain:+.5f}, gain_vs_2fam={gain:+.5f}) ===", flush=True)
    sys.exit(0 if gate else 2)


if __name__ == "__main__":
    main()
