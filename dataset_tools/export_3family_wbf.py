"""3-Family (D-FINE obj2coco + D-FINE obj365 + DEIMv2-DINOv3-X) 2,000-img OOF Cache,
Strict Nested-Fold (>=4/5 Folds) Weight/IoU Calibration, and 15-Model Test1000 WBF Export.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import (
    DENSE9,
    LEGACY_DEFAULT_LOCAL_GEOM,
    RARE3,
    infer_fold_views,
    local_cfg_geometry,
    summarize,
    wbf_weighted,
)
from dataset_tools.eval_cross_arch_deimv2_f0 import infer_deimv2_views
from train_prml_deimv2_rgbir import DEFAULT_DEIMV2_WEIGHTS, build_multimodal_deimv2
from prml.multimodal_dfine import read_three_modal_arrays
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_TEST_DIR,
    _box_area,
    _cell_index,
    _tile_rects,
    apply_export_postproc,
    compute_metrics,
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


@torch.no_grad()
def infer_deimv2_test_local(
    ckpt_path: Path,
    img_paths: list[Path],
    local_cfg: dict,
    img_hw: tuple[int, int] = (704, 1280),
    batch_size: int = 6,
    cand_k: int = 200,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int]:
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
    preds_all, shapes_all = [], []
    tiles_total = 0
    t0 = monotonic()

    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        triplets = [read_three_modal_arrays(p, include_raw_int=False) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        tensors = [pack_three_modal_tensor(*t, h_in, w_in) for t in triplets]
        base_preds = predict_batch(model, tensors, shapes, max_det=cand_k, conf_thr=0.001)

        lmaps = [{} for _ in chunk]
        reqs = []
        for bi, ((h, w), base) in enumerate(zip(shapes, base_preds)):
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

        for bi, (h, w) in enumerate(shapes):
            pred = fuse_local_tiles(base_preds[bi][:cand_k], lmaps[bi], h, w, g, p_rules, max_det=cand_k) if lmaps[bi] else base_preds[bi][:cand_k]
            preds_all.append(pred.astype(np.float32))
            shapes_all.append((h, w))

    print(f"  [Test1000 DEIMv2] {ckpt_path.parent.parent.name}/{ckpt_path.name}: 1000 imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return preds_all, shapes_all, tiles_total


def ensure_oof_cache(prefix: str, cache_path: Path, local_cfg: dict, is_deimv2: bool, batch_size: int = 6) -> dict:
    local_geom = local_cfg_geometry(local_cfg)
    ckpts = [ROOT / f"runs/{prefix}_f{k}/weights/swa.pt" for k in range(5)]
    cur_hashes = {str(k): sha256_file(cp) for k, cp in enumerate(ckpts) if cp.is_file()}
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.is_file():
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("local_geom") == local_geom and meta.get("img_hw") == [704, 1280] and (not cur_hashes or meta.get("ckpt_hashes") == cur_hashes):
                print(f"Loaded OOF cache (verified schema-2): {cache_path}", flush=True)
                with open(cache_path, "rb") as f:
                    return pickle.load(f)
            print(f"[CACHE INVALIDATED] Metadata mismatch in {meta_path}; rebuilding {cache_path}", flush=True)
        elif local_geom == LEGACY_DEFAULT_LOCAL_GEOM:
            print(f"Loaded OOF cache (legacy schema-1, default local_geom): {cache_path}", flush=True)
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        else:
            print(f"[CACHE INVALIDATED] Legacy OOF cache incompatible with local_geom={local_geom}", flush=True)
    split_dir = ROOT / "data/splits/kfold5_stratified_s20261210"
    caches = {}
    for k in range(5):
        ckpt = ckpts[k]
        val_paths = [Path(ln.strip()) for ln in (split_dir / f"fold_{k}/val.txt").read_text().splitlines() if ln.strip()]
        if is_deimv2:
            caches[k] = infer_deimv2_views(ckpt, val_paths, local_cfg, img_hw=(704, 1280), batch_size=batch_size, cand_k=200)
        else:
            caches[k] = infer_fold_views(ckpt, val_paths, local_cfg, img_hw=(704, 1280), batch_size=batch_size, cand_k=200, with_gt=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(caches, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache_path)
    meta_path.write_text(
        json.dumps(
            {
                "schema": 2,
                "prefix": prefix,
                "local_geom": local_geom,
                "img_hw": [704, 1280],
                "ckpt_hashes": cur_hashes,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved OOF cache -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return caches


def build_local_dict(caches: dict, local_cfg: dict, pre_k: int = 200) -> dict:
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]
    out = {}
    for k, recs in caches.items():
        lst = []
        for r in recs:
            h, w = r["hw"]
            loc = fuse_local_tiles(r["orig_g"][:pre_k], r["lmap"], h, w, g, p_rules, max_det=pre_k) if r["lmap"] else r["orig_g"][:pre_k]
            lst.append(loc.astype(np.float32))
        out[k] = lst
    return out


def eval_3fam_oof(c_coco: dict, l_coco: dict, l_o365: dict, l_deim: dict, weights: tuple[float, float, float], wbf_iou: float) -> tuple[dict, dict[int, float]]:
    w1, w2, w3 = weights
    all_recs = []
    per_fold = {}
    for k in range(5):
        f_recs = []
        for idx, r in enumerate(c_coco[k]):
            views, ws = [], []
            if w1 > 0:
                views.append(l_coco[k][idx]); ws.append(w1)
            if w2 > 0:
                views.append(l_o365[k][idx]); ws.append(w2)
            if w3 > 0:
                views.append(l_deim[k][idx]); ws.append(w3)
            pr = views[0][:200] if len(views) == 1 else wbf_weighted(views, weights=ws, iou_thr=wbf_iou, max_det=200)
            pr = apply_export_postproc(pr, min_side=12.0, nms_iou=0.85, max_det=100)
            f_recs.append({"gt": r["gt"], "gt_cls": r["gt_cls"], "tiny": r["tiny"], "pred": pr, "sub": r["sub"]})
        m = compute_metrics(f_recs)
        per_fold[k] = round(m["mAP50-95"], 5)
        all_recs.extend(f_recs)
    m_all = compute_metrics(all_recs)
    return summarize(m_all), per_fold, m_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/1214_3family_cv15_wbf")
    ap.add_argument("--family2-prefix", default="1213_obj365_rgbir")
    ap.add_argument("--family-weights", nargs=3, type=float, default=[1.0, 1.0, 1.25])
    ap.add_argument("--wbf-iou", type=float, default=0.65)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--skip-oof", action="store_true")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    local_cfg_path = ROOT / "config/infer/local_g3_42x45.json"
    local_cfg_sha = sha256_file(local_cfg_path)
    local_cfg = json.loads(local_cfg_path.read_text(encoding="utf-8"))

    best_cfg = (tuple(float(x) for x in args.family_weights), float(args.wbf_iou))
    best_s = None

    if not args.skip_oof:
        print("=== [1] Loading/Building 2,000-img OOF Caches for All 3 Families ===", flush=True)
        c_coco = ensure_oof_cache("1211_rgbir_cv5", ROOT / "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=False, batch_size=args.batch)
        c_o365 = ensure_oof_cache(args.family2_prefix, ROOT / f"runs/{args.family2_prefix}_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=False, batch_size=args.batch)
        c_deim = ensure_oof_cache("1214_deimv2_rgbir", ROOT / "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl", local_cfg, is_deimv2=True, batch_size=args.batch)
        for k in range(5):
            st0 = [r["stem"] for r in c_coco[k]]
            assert [r["stem"] for r in c_o365[k]] == st0 and [r["stem"] for r in c_deim[k]] == st0, f"OOF stem mismatch in fold {k}"

        l_coco = build_local_dict(c_coco, local_cfg, pre_k=200)
        l_o365 = build_local_dict(c_o365, local_cfg, pre_k=200)
        l_deim = build_local_dict(c_deim, local_cfg, pre_k=200)

        print("\n=== [2] 2,000-Image Unseen OOF Benchmark: 1-Fam vs 2-Fam vs 3-Fam ===", flush=True)
        s_c, pf_c, m_c = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, (1.0, 0.0, 0.0), 0.60)
        s_o, pf_o, m_o = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, (0.0, 1.0, 0.0), 0.60)
        s_d, pf_d, m_d = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, (0.0, 0.0, 1.0), 0.60)
        s_2, pf_2, m_2 = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, (1.0, 1.0, 0.0), 0.60)

        print(f"  [1-Fam D-FINE obj2coco] OOF={s_c} | folds={pf_c}", flush=True)
        print(f"  [1-Fam {args.family2_prefix:15s}] OOF={s_o} | folds={pf_o}", flush=True)
        print(f"  [1-Fam DEIMv2-DINOv3-X] OOF={s_d} | folds={pf_d}", flush=True)
        print(f"  [2-Fam coco + fam2    ] OOF={s_2} | folds={pf_2}", flush=True)

        print("\n  Per-class 2,000-img OOF Local+PP across the 3 families:", flush=True)
        for cname in CLASS_NAMES:
            vc = m_c["per_class"][cname]["mAP50-95"]
            vo = m_o["per_class"][cname]["mAP50-95"]
            vd = m_d["per_class"][cname]["mAP50-95"]
            print(f"    {cname:12s}: obj2coco={vc:.4f} | fam2={vo:.4f} | DEIMv2={vd:.4f}", flush=True)

        grid = [
            ((1.0, 1.0, 0.75), 0.60),
            ((1.0, 1.0, 1.0), 0.60),
            ((1.0, 1.0, 1.25), 0.60),
            ((1.0, 1.0, 1.0), 0.65),
            ((1.0, 1.0, 1.25), 0.65),
            ((1.0, 0.9, 1.1), 0.65),
        ]
        best_cfg, best_s, best_m = None, None, None
        sweep = []
        print("\n  3-Family OOF Sweep (require >=4/5 folds beating 2-Family):", flush=True)
        for ws, iou_t in grid:
            s3, pf3, m3 = eval_3fam_oof(c_coco, l_coco, l_o365, l_deim, ws, iou_t)
            wins2 = sum(1 for k in range(5) if pf3[k] > pf_2[k])
            diff2 = round(s3["mAP50-95"] - s_2["mAP50-95"], 5)
            diff1 = round(s3["mAP50-95"] - s_c["mAP50-95"], 5)
            sweep.append({"weights": list(ws), "wbf_iou": iou_t, "oof": s3, "folds": pf3, "wins_vs_2fam": wins2, "diff_vs_2fam": diff2, "diff_vs_coco": diff1})
            print(f"    w={ws} iou={iou_t:.2f} | OOF={s3['mAP50-95']:.5f} (vs2fam={diff2:+.5f}, vsCoco={diff1:+.5f}, d9={s3['dense9']:.5f}, r3={s3['rare3']:.5f}, m75={s3['mAP75']:.4f}) | wins={wins2}/5", flush=True)
            if wins2 >= 4 and (best_s is None or s3["mAP50-95"] > best_s["mAP50-95"]):
                best_cfg = (ws, iou_t)
                best_s = s3
                best_m = m3

        audit = {
            "single_families": {"obj2coco": s_c, args.family2_prefix: s_o, "deimv2": s_d},
            "two_family": {"oof": s_2, "folds": pf_2},
            "three_family_sweep": sweep,
            "selected": {"weights": list(best_cfg[0]), "wbf_iou": best_cfg[1], "oof": best_s} if best_cfg else None,
        }
        audit_path = ROOT / f"runs/{args.family2_prefix}_oof/oof_3family_summary.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved 3-family OOF summary -> {audit_path}", flush=True)

    if args.skip_export or best_cfg is None:
        return

    ws_sel, iou_sel = best_cfg
    print(f"\n=== [3] Exporting 15-Model 3-Family WBF (fam2={args.family2_prefix}, weights={ws_sel}, iou={iou_sel}) -> {args.out_dir} ===", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_images = sorted(p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}
    assert len(expected) == 1000

    from dataset_tools.export_cv5_wbf import infer_one_checkpoint

    t0 = monotonic()
    per_model_preds, model_weights = [], []
    shapes_all = []
    ckpt_hashes = {}
    total_tiles = 0

    for fam_idx, (prefix, is_dv) in enumerate([("1211_rgbir_cv5", False), (args.family2_prefix, False), ("1214_deimv2_rgbir", True)]):
        w_f = float(ws_sel[fam_idx])
        fam_ckpts = [ROOT / f"runs/{prefix}_f{k}/weights/swa.pt" for k in range(5)]
        fam_hashes = {str(cp): sha256_file(cp) for cp in fam_ckpts}
        cache_p = ROOT / f"runs/{prefix}_oof/test1000_preds_swa_k200.pkl"
        fam_preds = None
        if cache_p.is_file():
            try:
                with open(cache_p, "rb") as f:
                    cached = pickle.load(f)
                if (
                    cached.get("ckpt_hashes") == fam_hashes
                    and cached.get("local_cfg_sha256") == local_cfg_sha
                    and cached.get("img_hw") == [704, 1280]
                    and len(cached.get("preds", [])) == 5
                ):
                    fam_preds = cached["preds"]
                    shapes_all = cached["shapes"]
                    total_tiles += int(cached.get("tiles", 0))
                    print(f"  [Test1000 CACHE HIT] {prefix} <- {cache_p}", flush=True)
            except Exception as exc:
                print(f"  [Test1000 CACHE MISS] {prefix}: {exc}", flush=True)

        if fam_preds is None:
            fam_preds = []
            fam_tiles = 0
            for cp in fam_ckpts:
                if is_dv:
                    preds, shapes, tiles = infer_deimv2_test_local(cp, all_images, local_cfg, img_hw=(704, 1280), batch_size=args.batch, cand_k=200)
                else:
                    preds, shapes, tiles = infer_one_checkpoint(cp, all_images, local_cfg, img_hw=(704, 1280), batch_size=args.batch, conf_thr=0.001, max_det=200)
                fam_preds.append(preds)
                shapes_all = shapes
                fam_tiles += tiles
            total_tiles += fam_tiles
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_p, "wb") as f:
                pickle.dump(
                    {
                        "ckpt_hashes": fam_hashes,
                        "local_cfg_sha256": local_cfg_sha,
                        "img_hw": [704, 1280],
                        "preds": fam_preds,
                        "shapes": shapes_all,
                        "tiles": fam_tiles,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            print(f"  [Test1000 CACHED] {prefix} -> {cache_p} ({cache_p.stat().st_size / 1e6:.1f} MB)", flush=True)

        for cp, preds in zip(fam_ckpts, fam_preds):
            ckpt_hashes[str(cp)] = {"sha256": fam_hashes[str(cp)], "weight": w_f}
            per_model_preds.append(preds)
            model_weights.append(w_f)

    staged = args.out_dir / "results.zip.tmp"
    dest = args.out_dir / "results.zip"
    written = set()
    class_counts, high_conf_counts = Counter(), Counter()
    empties = at_cap = 0
    tri_001147 = []

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for idx, p in enumerate(all_images):
            name = f"{p.stem}.txt"
            h, w = shapes_all[idx]
            fused = wbf_weighted([m[idx] for m in per_model_preds], weights=model_weights, iou_thr=iou_sel, max_det=200)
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
        "candidate": args.out_dir.name,
        "n_models": len(per_model_preds),
        "family_weights": list(ws_sel),
        "wbf_iou": iou_sel,
        "oof_selected": best_s,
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
    (args.out_dir / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("=== [15-MODEL 3-FAMILY WBF EXPORT DONE] ===", flush=True)


if __name__ == "__main__":
    main()
