"""Evaluate LW-DETR-XLarge-obj365 on fold_0 (relaxed gate) or full 5-fold 2,000-img OOF,
and cache its OOF views (oof_cache_swa_k200.pkl) seamlessly for Meta-Stacker / 4-Family WBF.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import sys
from time import monotonic

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import flip_boxes_x, local_cfg_geometry, sha256_file, summarize, wbf_weighted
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
from train_prml_lwdetr_rgbir import DEFAULT_LWDETR_WEIGHTS, build_multimodal_lwdetr
from train_prml_mmgdino_3modal import image_subdomain


@torch.no_grad()
def infer_lwdetr_views(ckpt_path: Path, img_paths: list[Path], local_cfg: dict, batch_size: int = 8) -> list[dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck
    model = build_multimodal_lwdetr(DEFAULT_LWDETR_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None)
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    g = int(local_cfg["grid"])
    fw, fh = float(local_cfg["fw"]), float(local_cfg["fh"])
    p_rules = local_cfg["params"]
    edge_margin = 8
    out_recs = []
    tiles_total = 0
    t0 = monotonic()

    def _load_one(p: Path):
        rgb, ir, d = read_three_modal_arrays(p, include_raw_int=False)
        t = pack_three_modal_tensor(rgb, ir, d, 704, 1280)
        return p, rgb, ir, d, rgb.shape[:2], t

    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(img_paths), batch_size):
            chunk = img_paths[start : start + batch_size]
            loaded = list(pool.map(_load_one, chunk))
            shapes = [it[4] for it in loaded]
            tensors = [it[5] for it in loaded]

            orig_g = predict_batch(model, tensors, shapes, max_det=200, conf_thr=0.001)
            flip_raw = predict_batch(model, [torch.flip(t, dims=[-1]) for t in tensors], shapes, max_det=200, conf_thr=0.001)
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
                    _, rgb, ir, d, _, _ = loaded[bi]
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

            for (p, _, _, _, (h, w), _), og, hg, lmap in zip(loaded, orig_g, hflip_g, lmaps):
                cls, xyxy = load_yolo_labels(p, label_dir=None)
                gt_px = xyxy * np.array([w, h, w, h], dtype=np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
                tiny = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) < 0.001) if len(xyxy) else np.zeros((0,), dtype=bool)
                out_recs.append(
                    {
                        "stem": p.stem,
                        "ext": p.suffix.lower(),
                        "sub": image_subdomain(p),
                        "hw": (h, w),
                        "orig_g": og.astype(np.float32),
                        "hflip_g": hg.astype(np.float32),
                        "lmap": lmap,
                        "gt": gt_px,
                        "gt_cls": cls,
                        "tiny": tiny,
                    }
                )

    print(f"  Inferred LW-DETR {ckpt_path.parent.parent.name}/{ckpt_path.name}: {len(img_paths)} imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return out_recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="1217_lwdetr_rgbir")
    ap.add_argument("--mode", choices=("fold0_gate", "cv5"), required=True)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    local_cfg_raw = (ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8")
    local_cfg = json.loads(local_cfg_raw)
    local_cfg_sha = hashlib.sha256(local_cfg_raw.encode("utf-8")).hexdigest()
    local_geom = local_cfg_geometry(local_cfg)
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]
    split_dir = ROOT / "data/splits/kfold5_stratified_s20261210"

    with open(ROOT / "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl", "rb") as f:
        c_coco = pickle.load(f)
    with open(ROOT / "runs/1213_obj365_rgbir_oof/oof_cache_swa_k200.pkl", "rb") as f:
        c_o365 = pickle.load(f)
    with open(ROOT / "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl", "rb") as f:
        c_deim = pickle.load(f)

    def make_loc(recs):
        return [
            (fuse_local_tiles(r["orig_g"][:200], r["lmap"], r["hw"][0], r["hw"][1], g, p_rules, max_det=200) if r["lmap"] else r["orig_g"][:200])
            for r in recs
        ]

    folds = [0] if args.mode == "fold0_gate" else [0, 1, 2, 3, 4]
    cache_name = "oof_cache_f0_swa_k200.pkl" if args.mode == "fold0_gate" else "oof_cache_swa_k200.pkl"
    cache_path = ROOT / f"runs/{args.prefix}_oof/{cache_name}"
    meta_path = cache_path.with_suffix(".meta.json")
    cur_hashes = {str(k): sha256_file(ROOT / f"runs/{args.prefix}_f{k}/weights/swa.pt") for k in folds}
    c_lw: dict = {}
    old_hashes: dict = {}
    if cache_path.is_file() and meta_path.is_file():
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if old_meta.get("local_geom") == local_geom and old_meta.get("img_hw") == [704, 1280]:
            with open(cache_path, "rb") as f:
                c_lw = pickle.load(f)
            old_hashes = old_meta.get("ckpt_hashes", {})
    elif args.mode == "cv5":
        f0_path = ROOT / f"runs/{args.prefix}_oof/oof_cache_f0_swa_k200.pkl"
        f0_meta_path = f0_path.with_suffix(".meta.json")
        if f0_path.is_file() and f0_meta_path.is_file():
            f0_meta = json.loads(f0_meta_path.read_text(encoding="utf-8"))
            if f0_meta.get("local_geom") == local_geom and f0_meta.get("img_hw") == [704, 1280] and f0_meta.get("ckpt_hashes", {}).get("0") == cur_hashes["0"]:
                with open(f0_path, "rb") as f:
                    c_lw[0] = pickle.load(f)[0]
                old_hashes["0"] = cur_hashes["0"]

    for k in folds:
        if k not in c_lw or old_hashes.get(str(k)) != cur_hashes[str(k)]:
            vp = [Path(ln.strip()) for ln in (split_dir / f"fold_{k}/val.txt").read_text().splitlines() if ln.strip()]
            c_lw[k] = infer_lwdetr_views(ROOT / f"runs/{args.prefix}_f{k}/weights/swa.pt", vp, local_cfg, batch_size=args.batch)
        stems_ref = [r["stem"] for r in c_coco[k]]
        assert [r["stem"] for r in c_o365[k]] == stems_ref, f"OOF stem mismatch: obj365 fold {k}"
        assert [r["stem"] for r in c_deim[k]] == stems_ref, f"OOF stem mismatch: deimv2 fold {k}"
        assert [r["stem"] for r in c_lw[k]] == stems_ref, f"OOF stem mismatch: lwdetr fold {k}"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(c_lw, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache_path)
    meta_path.write_text(
        json.dumps(
            {
                "schema": 2,
                "mode": args.mode,
                "folds": folds,
                "local_cfg_sha256": local_cfg_sha,
                "local_geom": local_geom,
                "img_hw": [704, 1280],
                "ckpt_hashes": cur_hashes,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.mode == "fold0_gate":
        lc, lo, ld, ll = make_loc(c_coco[0]), make_loc(c_o365[0]), make_loc(c_deim[0]), make_loc(c_lw[0])

        def ev0(preds):
            recs = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(p, 12.0, 0.85, 100), "sub": r["sub"]} for r, p in zip(c_coco[0], preds)]
            m = compute_metrics(recs)
            nt = float(np.mean([m["per_class"][c]["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"]))
            return m, summarize(m), round(nt, 5)

        m_lw, s_lw, nt_lw = ev0([p[:200] for p in ll])
        _, s_3b, nt_3b = ev0([wbf_weighted([a, b, c], [1.0, 1.0, 1.25], iou_thr=0.65, max_det=200) for a, b, c in zip(lc, lo, ld)])
        print(f"[LW-DETR f0 alone ] {s_lw} | no_tri={nt_lw}", flush=True)
        print(f"[3-Fam f0 baseline] {s_3b} | no_tri={nt_3b}", flush=True)

        best_g, best_nt_g = -1.0, -1.0
        for w_lw in (0.4, 0.65, 0.9, 1.15):
            _, s4, nt4 = ev0([wbf_weighted([a, b, c, d], [1.0, 1.0, 1.25, w_lw], iou_thr=0.65, max_det=200) for a, b, c, d in zip(lc, lo, ld, ll)])
            g4 = round(s4["mAP50-95"] - s_3b["mAP50-95"], 5)
            g_nt = round(nt4 - nt_3b, 5)
            print(f"  [4-Fam + LW-DETR({w_lw:.2f})] {s4} | gain={g4:+.5f} | no_tri_gain={g_nt:+.5f}", flush=True)
            best_g = max(best_g, g4)
            best_nt_g = max(best_nt_g, g_nt)

        ab = json.loads((ROOT / f"runs/{args.prefix}_f0/modality_ablation.json").read_text())
        ir_gain = float(ab["full"]["mAP50-95"]) - float(ab["rgb_only"]["mAP50-95"])
        # Relaxed gate requested by user: single >= 0.505, positive IR gain, and any positive 4-fam / no_tri gain
        passed = (s_lw["mAP50-95"] >= 0.505) and (ir_gain > 0.0) and (best_g >= 0.0005 or best_nt_g >= 0.0005)
        print(f"=== LWDETR_F0_GATE_PASSED={passed} (single={s_lw['mAP50-95']:.5f}, ir_gain={ir_gain:+.5f}, best_gain={best_g:+.5f}, no_tri_gain={best_nt_g:+.5f}) ===", flush=True)
        sys.exit(0 if passed else 2)

    # Full CV5 evaluation
    all_lw, all_3b = [], []
    for k in range(5):
        ll = make_loc(c_lw[k])
        for r, p in zip(c_coco[k], ll):
            all_lw.append({"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(p[:200], 12.0, 0.85, 100), "sub": r["sub"]})
    m_lw5 = compute_metrics(all_lw)
    print(f"=== LW-DETR CV5 Single-Family 2,000-img OOF: {summarize(m_lw5)} ===", flush=True)

    for w_lw in (0.4, 0.65, 0.9, 1.15):
        all_4, pf_4, pf_3 = [], {}, {}
        for k in range(5):
            lc, lo, ld, ll = make_loc(c_coco[k]), make_loc(c_o365[k]), make_loc(c_deim[k]), make_loc(c_lw[k])
            fr3 = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(wbf_weighted([a, b, c], [1.0, 1.0, 1.25], 0.65, 200), 12.0, 0.85, 100), "sub": r["sub"]} for r, a, b, c in zip(c_coco[k], lc, lo, ld)]
            fr4 = [{"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": apply_export_postproc(wbf_weighted([a, b, c, d], [1.0, 1.0, 1.25, w_lw], 0.65, 200), 12.0, 0.85, 100), "sub": r["sub"]} for r, a, b, c, d in zip(c_coco[k], lc, lo, ld, ll)]
            pf_3[k] = round(compute_metrics(fr3)["mAP50-95"], 5)
            pf_4[k] = round(compute_metrics(fr4)["mAP50-95"], 5)
            all_4.extend(fr4)
        m4 = compute_metrics(all_4)
        s4 = summarize(m4)
        wins = sum(1 for k in range(5) if pf_4[k] > pf_3[k])
        nt4 = round(float(np.mean([m4["per_class"][c]["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"])), 5)
        print(f"  [CV5 4-Fam + LW-DETR({w_lw:.2f})] {s4} | diff={s4['mAP50-95']-0.57322:+.5f} | no_tri={nt4} | wins={wins}/5 | folds={pf_4}", flush=True)


if __name__ == "__main__":
    main()
