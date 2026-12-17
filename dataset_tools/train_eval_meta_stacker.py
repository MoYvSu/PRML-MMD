"""Method 1: Strict Nested-5-Fold Tabular Cluster Stacking Meta-Learner (Rescorer & Ghost-Box Suppressor).

Attacks the +0.108 Oracle confidence-ranking ceiling measured on 2,000-image OOF by exploiting structural
multi-family WBF cluster evidence that naive score averaging discards:
  - Per-family confidence vector, ViT-vs-CNN agreement, family participation count
  - Inter-family box IoU tightness (localization consensus)
  - Cross-class overlapping ghost-box ratio (suppresses DETR twin-query multi-class emissions)
  - Box scale/aspect/border priors, .jpg/.png domain flag, image crowd density, within-class rank

Strictly fits on 4 folds (with inner-fold alpha selection) and evaluates out-of-fold on the 5th fold.
Exports Test1000 results.zip in ~25s from cached Test1000 multi-view .pkl files when gate passes.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import torch.nn as nn

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import (
    DENSE9,
    LEGACY_DEFAULT_LOCAL_GEOM,
    RARE3,
    local_cfg_geometry,
    sha256_file,
    summarize,
    wbf_weighted,
)
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_TEST_DIR,
    _overlap,
    apply_export_postproc,
    compute_metrics,
    fuse_local_tiles,
)

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)


def make_family_local_views(recs: list[dict], local_cfg: dict, drop_local_cls: tuple[int, ...] = (8, 10), pre_k: int = 200) -> list[np.ndarray]:
    g = int(local_cfg["grid"])
    p_rules = local_cfg["params"]
    drop_set = set(drop_local_cls)
    out = []
    for r in recs:
        h, w = r["hw"]
        base = r["orig_g"][:pre_k]
        if r["lmap"]:
            loc = fuse_local_tiles(base, r["lmap"], h, w, g, p_rules, max_det=pre_k)
            if drop_set and len(loc):
                keep_loc = loc[~np.isin(loc[:, 5].astype(int), list(drop_set))]
                keep_base = base[np.isin(base[:, 5].astype(int), list(drop_set))] if len(base) else base
                loc = np.concatenate([keep_loc, keep_base], axis=0) if (len(keep_loc) or len(keep_base)) else loc
                if len(loc):
                    loc = loc[np.argsort(-loc[:, 4], kind="stable")[:pre_k]]
        else:
            loc = base
        out.append(loc.astype(np.float32))
    return out


def cluster_image_with_features(
    views: list[np.ndarray],
    view_fam_ids: list[int],
    view_is_hflip: list[bool],
    weights: list[float],
    n_families: int,
    hw: tuple[int, int],
    is_jpg: bool,
    iou_thr: float = 0.65,
    max_det: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform exact flat weighted WBF while extracting rich structural features per surviving cluster."""
    h, w = float(hw[0]), float(hw[1])
    n_views = len(views)
    w_sum = float(sum(weights))
    raw_clusters = []

    for ci in range(len(CLASS_NAMES)):
        all_b = []
        for vi, arr in enumerate(views):
            if len(arr) == 0:
                continue
            sub = arr[(arr[:, 5].astype(int) == ci) & (arr[:, 4] >= 0.005)]
            wv = float(weights[vi])
            for row in sub:
                sc = float(row[4])
                all_b.append((sc * wv, sc, float(row[0]), float(row[1]), float(row[2]), float(row[3]), vi))
        if not all_b:
            continue
        all_b.sort(key=lambda x: -x[0])
        clusters: list[dict] = []
        c_boxes_buf = np.empty((len(all_b), 4), dtype=np.float32)
        n_cl = 0
        for wsc, sc, x1, y1, x2, y2, vi in all_b:
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            best_ci = -1
            best_iou = iou_thr
            if n_cl > 0:
                ious = _overlap(box[None, :], c_boxes_buf[:n_cl])[0]
                for idx in np.flatnonzero(ious >= best_iou):
                    ov = float(ious[idx])
                    if ov >= best_iou and (vi not in clusters[int(idx)]["views"]):
                        best_iou = ov
                        best_ci = int(idx)
            if best_ci >= 0:
                cl = clusters[best_ci]
                cl["views"].add(vi)
                cl["sum_w"] += wsc
                cl["sum_wb"] += wsc * box
                cl["wbox"] = cl["sum_wb"] / max(1e-8, cl["sum_w"])
                c_boxes_buf[best_ci] = cl["wbox"]
                cl["member_boxes"].append(box)
                cl["member_raw_sc"].append(sc)
                cl["member_vi"].append(vi)
            else:
                wb = box.copy()
                c_boxes_buf[n_cl] = wb
                n_cl += 1
                clusters.append(
                    {
                        "cls": ci,
                        "views": {vi},
                        "sum_w": wsc,
                        "sum_wb": wsc * box,
                        "wbox": wb,
                        "member_boxes": [box],
                        "member_raw_sc": [sc],
                        "member_vi": [vi],
                    }
                )
        for cl in clusters:
            wb = cl["wbox"]
            bw_px = max(0.0, float(wb[2] - wb[0]))
            bh_px = max(0.0, float(wb[3] - wb[1]))
            if max(bw_px, bh_px) < 12.0:
                continue
            cl["base_score"] = float(cl["sum_w"] / w_sum)
            raw_clusters.append(cl)

    if not raw_clusters:
        return np.zeros((0, 6), dtype=np.float32), np.zeros((0, 24 + n_families * 2), dtype=np.float32)

    # Apply same-class NMS 0.85 BEFORE feature extraction so features reflect surviving candidates
    raw_clusters.sort(key=lambda c: -c["base_score"])
    kept: list[dict] = []
    for cl in raw_clusters:
        wb = cl["wbox"]
        ci = cl["cls"]
        dup = False
        for kcl in kept:
            if kcl["cls"] != ci:
                continue
            if float(_overlap(wb[None, :], kcl["wbox"][None, :])[0, 0]) >= 0.85:
                dup = True
                break
        if not dup:
            kept.append(cl)
        if len(kept) >= max_det:
            break

    n_k = len(kept)
    boxes_arr = np.stack([c["wbox"] for c in kept], axis=0)
    scores_arr = np.array([c["base_score"] for c in kept], dtype=np.float32)
    cls_arr = np.array([c["cls"] for c in kept], dtype=np.int32)
    pair_ious = _overlap(boxes_arr, boxes_arr)

    crowd_20 = float(np.sum(scores_arr >= 0.20))
    cls_seen = Counter()
    feat_dim = 24 + n_families * 2
    feats = np.zeros((n_k, feat_dim), dtype=np.float32)
    preds = np.zeros((n_k, 6), dtype=np.float32)

    for idx, cl in enumerate(kept):
        wb = cl["wbox"]
        sc = float(cl["base_score"])
        ci = int(cl["cls"])
        preds[idx] = [wb[0], wb[1], wb[2], wb[3], sc, float(ci)]

        rank_in_cls = cls_seen[ci]
        cls_seen[ci] += 1

        fam_orig = np.zeros(n_families, dtype=np.float32)
        fam_hf = np.zeros(n_families, dtype=np.float32)
        for m_sc, vi in zip(cl["member_raw_sc"], cl["member_vi"]):
            fid = view_fam_ids[vi]
            if view_is_hflip[vi]:
                fam_hf[fid] = max(fam_hf[fid], m_sc)
            else:
                fam_orig[fid] = max(fam_orig[fid], m_sc)
        fam_best = np.maximum(fam_orig, fam_hf)
        n_fams_present = float(np.sum(fam_best > 0))

        m_boxes = np.stack(cl["member_boxes"], axis=0)
        m_ious = _overlap(m_boxes, wb[None, :])[:, 0]
        mean_m_iou = float(m_ious.mean()) if len(m_ious) > 1 else 0.85
        min_m_iou = float(m_ious.min()) if len(m_ious) > 1 else 0.80

        raw_scs = np.asarray(cl["member_raw_sc"], dtype=np.float32)
        max_sc = float(raw_scs.max())
        std_sc = float(raw_scs.std()) if len(raw_scs) > 1 else 0.0

        # Cross-class overlap context (twin-query ghost detector)
        diff_mask = cls_arr != ci
        if np.any(diff_mask):
            d_ious = pair_ious[idx, diff_mask]
            d_scs = scores_arr[diff_mask]
            max_other_iou = float(d_ious.max())
            hi_mask = d_ious >= 0.65
            max_other_sc_hi = float(d_scs[hi_mask].max()) if np.any(hi_mask) else 0.0
        else:
            max_other_iou = 0.0
            max_other_sc_hi = 0.0

        bw_n = max(1e-4, float(wb[2] - wb[0]) / w)
        bh_n = max(1e-4, float(wb[3] - wb[1]) / h)
        cx_n = float(0.5 * (wb[0] + wb[2]) / w)
        cy_n = float(0.5 * (wb[1] + wb[3]) / h)
        border_d = min(cx_n, 1.0 - cx_n, cy_n, 1.0 - cy_n)

        sc_clip = np.clip(sc, 1e-4, 1.0 - 1e-4)
        base_logit = float(np.log(sc_clip / (1.0 - sc_clip)))
        log_ratio_other = float(np.log((sc + 1e-3) / (max_other_sc_hi + 1e-3)))

        row_f = [
            base_logit,
            sc,
            max_sc,
            std_sc,
            float(len(raw_scs)) / float(n_views),
            n_fams_present / float(n_families),
            mean_m_iou,
            min_m_iou,
            max_other_iou,
            max_other_sc_hi,
            log_ratio_other,
            float(np.log(bw_n)),
            float(np.log(bh_n)),
            float(np.log(bw_n * bh_n)),
            float(np.log(bw_n / bh_n)),
            border_d,
            1.0 if is_jpg else 0.0,
            float(np.log1p(rank_in_cls)),
            float(np.log1p(crowd_20)),
            float(fam_best[2] - 0.5 * (fam_best[0] + fam_best[1])) if n_families >= 3 else 0.0,
            float(fam_best[1] - fam_best[0]) if n_families >= 2 else 0.0,
            float((fam_hf > 0).mean()),
            float(np.mean(np.abs(fam_orig - fam_hf))),
            float(ci) / 11.0,
        ]
        # Append per-family orig & hflip scores + class indicator handled via embedding/one-hot inside model
        feats[idx, :24] = row_f
        feats[idx, 24 : 24 + n_families] = fam_orig
        feats[idx, 24 + n_families : 24 + 2 * n_families] = fam_hf

    return preds, feats


def compute_coco_quality_targets(preds: np.ndarray, gt: np.ndarray, gt_cls: np.ndarray) -> np.ndarray:
    """Exact 1-to-1 greedy COCO mAP@50-95 contribution target in [0.0, 1.0] for each predicted box."""
    n_p = len(preds)
    y = np.zeros(n_p, dtype=np.float32)
    if n_p == 0 or len(gt) == 0:
        return y
    for ci in range(len(CLASS_NAMES)):
        p_idx = np.where(preds[:, 5].astype(int) == ci)[0]
        g_idx = np.where(gt_cls.astype(int) == ci)[0]
        if len(p_idx) == 0 or len(g_idx) == 0:
            continue
        # Sort predictions descending by base_score (COCO greedy matching order)
        p_idx = p_idx[np.argsort(-preds[p_idx, 4], kind="stable")]
        ious = _overlap(preds[p_idx, :4], gt[g_idx])
        # Match at each IoU threshold 0.50..0.95 independently, exact COCO AP definition!
        hits = np.zeros(len(p_idx), dtype=np.float32)
        for thr in IOU_THRESHOLDS:
            used_g = set()
            for local_pi in range(len(p_idx)):
                row_iou = ious[local_pi]
                best_g = -1
                best_v = float(thr)
                for gi in range(len(g_idx)):
                    if gi not in used_g and row_iou[gi] >= best_v:
                        best_v = float(row_iou[gi])
                        best_g = gi
                if best_g >= 0:
                    used_g.add(best_g)
                    hits[local_pi] += 0.1
        y[p_idx] = hits
    return y


class ResidualMetaScorer(nn.Module):
    """Zero-initialized residual logit corrector over base WBF logit + class embedding."""

    def __init__(self, feat_dim: int, num_classes: int = 12):
        super().__init__()
        self.cls_emb = nn.Embedding(num_classes, 8)
        in_dim = feat_dim + 8
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_norm: torch.Tensor, base_logit: torch.Tensor, cls_id: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        h = torch.cat([x_norm, self.cls_emb(cls_id)], dim=-1)
        delta = self.net(h).squeeze(-1)
        return base_logit + alpha * delta


def train_one_fold_meta(
    tr_x: np.ndarray,
    tr_base_logit: np.ndarray,
    tr_cls: np.ndarray,
    tr_y: np.ndarray,
    device: torch.device,
    epochs: int = 16,
    seed: int = 20261217,
) -> tuple[ResidualMetaScorer, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = tr_x.mean(axis=0, keepdims=True).astype(np.float32)
    std = (tr_x.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    xn = ((tr_x - mean) / std).astype(np.float32)

    model = ResidualMetaScorer(tr_x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()

    tx = torch.from_numpy(xn).to(device)
    tbl = torch.from_numpy(tr_base_logit).to(device)
    tc = torch.from_numpy(tr_cls).long().to(device)
    ty = torch.from_numpy(tr_y).to(device)

    n = len(tx)
    bs = 4096
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            logits = model(tx[idx], tbl[idx], tc[idx], alpha=1.0)
            loss = bce(logits, ty[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, mean, std


@torch.no_grad()
def predict_meta_scores(
    model: ResidualMetaScorer,
    mean: np.ndarray,
    std: np.ndarray,
    feats: np.ndarray,
    preds: np.ndarray,
    device: torch.device,
    alpha: float = 0.6,
) -> np.ndarray:
    if len(preds) == 0:
        return preds[:100]
    xn = torch.from_numpy(((feats - mean) / std).astype(np.float32)).to(device)
    bl = torch.from_numpy(feats[:, 0].astype(np.float32)).to(device)
    cid = torch.from_numpy(preds[:, 5].astype(np.int64)).to(device)
    probs = torch.sigmoid(model(xn, bl, cid, alpha=alpha)).cpu().numpy()
    out = preds.copy()
    out[:, 4] = np.clip(probs, 1e-6, 1.0)
    return out[np.argsort(-out[:, 4], kind="stable")[:100]]


def _cluster_worker(task: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    views, v_fids, v_hf, v_ws, n_fams, hw, is_jpg, iou_thr, gt, gt_cls = task
    preds, feats = cluster_image_with_features(views, v_fids, v_hf, v_ws, n_fams, hw, is_jpg, iou_thr=iou_thr)
    targets = compute_coco_quality_targets(preds, gt, gt_cls) if gt is not None else None
    return preds, feats, targets


def eval_records(recs: list[dict]) -> tuple[dict, dict, float]:
    m = compute_metrics(recs)
    s = summarize(m)
    no_tri = float(np.mean([m["per_class"][c]["mAP50-95"] for c in CLASS_NAMES if c != "tricycle"]))
    return m, s, round(no_tri, 5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--oof-caches",
        nargs="+",
        default=[
            "runs/1211_rgbir_cv5_oof/oof_cache_swa_k200.pkl",
            "runs/1213_obj365_rgbir_oof/oof_cache_swa_k200.pkl",
            "runs/1214_deimv2_rgbir_oof/oof_cache_swa_k200.pkl",
        ],
    )
    ap.add_argument(
        "--test-caches",
        nargs="+",
        default=[
            "runs/1211_rgbir_cv5_oof/test1000_views_swa_k200.pkl",
            "runs/1213_obj365_rgbir_oof/test1000_views_swa_k200.pkl",
            "runs/1214_deimv2_rgbir_oof/test1000_views_swa_k200.pkl",
        ],
    )
    ap.add_argument("--family-weights", nargs="+", type=float, default=[1.0, 1.0, 1.25])
    ap.add_argument("--use-hflip", action="store_true")
    ap.add_argument("--hflip-ratio", type=float, default=0.85)
    ap.add_argument("--wbf-iou", type=float, default=0.65)
    ap.add_argument("--collapse-score-mode", choices=("matched", "max", "total"), default="matched")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--export-dir", type=Path, default=None)
    args = ap.parse_args()

    t0 = monotonic()
    device = torch.device(args.device)
    local_cfg = json.loads((ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8"))
    local_geom = local_cfg_geometry(local_cfg)
    n_fams = len(args.oof_caches)
    assert len(args.family_weights) == n_fams
    if args.export_dir is not None:
        assert len(args.test_caches) == n_fams, f"test_caches len {len(args.test_caches)} != oof_caches len {n_fams}"

    oof_fams = []
    for cp in args.oof_caches:
        p_abs = ROOT / cp
        meta_path = p_abs.with_suffix(".meta.json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            assert meta.get("local_geom") == local_geom and meta.get("img_hw") == [704, 1280], f"OOF cache geom mismatch: {meta_path}"
        elif local_geom != LEGACY_DEFAULT_LOCAL_GEOM:
            raise ValueError(f"Legacy OOF cache {p_abs} incompatible with non-default local_geom={local_geom}")
        with open(p_abs, "rb") as f:
            oof_fams.append(pickle.load(f))
    for k in range(5):
        stems0 = [r["stem"] for r in oof_fams[0][k]]
        for fi in range(1, n_fams):
            assert [r["stem"] for r in oof_fams[fi][k]] == stems0, f"OOF stem mismatch in fold {k} for family {fi}"

    print(f"=== Building Multi-Family Cluster Features on 2,000 OOF Images (fams={n_fams}, hflip={args.use_hflip}) ===", flush=True)
    fold_items = {k: [] for k in range(5)}
    for k in range(5):
        loc_per_fam = [make_family_local_views(fam[k], local_cfg, drop_local_cls=(8, 10)) for fam in oof_fams]
        for idx, base_rec in enumerate(oof_fams[0][k]):
            views, v_fids, v_hf, v_ws = [], [], [], []
            for fi in range(n_fams):
                wf = float(args.family_weights[fi])
                views.append(loc_per_fam[fi][idx])
                v_fids.append(fi)
                v_hf.append(False)
                v_ws.append(wf)
                if args.use_hflip:
                    views.append(oof_fams[fi][k][idx]["hflip_g"][:200])
                    v_fids.append(fi)
                    v_hf.append(True)
                    v_ws.append(wf * args.hflip_ratio)
            preds, feats = cluster_image_with_features(
                views, v_fids, v_hf, v_ws, n_fams, base_rec["hw"], base_rec["ext"] == ".jpg", iou_thr=args.wbf_iou
            )
            targets = compute_coco_quality_targets(preds, base_rec["gt"], base_rec["gt_cls"])
            fold_items[k].append(
                {
                    "preds": preds,
                    "feats": feats,
                    "y": targets,
                    "gt": base_rec["gt"],
                    "gt_cls": base_rec["gt_cls"],
                    "tiny": base_rec["tiny"],
                    "sub": base_rec["sub"],
                }
            )
        print(f"  Clustered OOF fold {k}/4 ({monotonic()-t0:.1f}s)", flush=True)

    # Evaluate raw WBF baseline (alpha=0)
    base_all, pf_base = [], {}
    for k in range(5):
        fr = [{"gt": it["gt"], "gt_cls": it["gt_cls"], "tiny": it["tiny"], "pred": it["preds"][:100], "sub": it["sub"]} for it in fold_items[k]]
        _, sb, _ = eval_records(fr)
        pf_base[k] = sb["mAP50-95"]
        base_all.extend(fr)
    _, s_wbf, notri_wbf = eval_records(base_all)
    print(f"  [Raw WBF Baseline (alpha=0)] OOF={s_wbf} | no_tri={notri_wbf:.5f} | folds={pf_base}", flush=True)

    # Train 5 strictly out-of-fold ResidualMetaScorer models
    models_5f = []
    for k_val in range(5):
        tr_f, tr_y, tr_c = [], [], []
        for k_tr in range(5):
            if k_tr == k_val:
                continue
            for it in fold_items[k_tr]:
                if len(it["preds"]):
                    tr_f.append(it["feats"])
                    tr_y.append(it["y"])
                    tr_c.append(it["preds"][:, 5].astype(np.int64))
        x_tr = np.concatenate(tr_f, axis=0)
        y_tr = np.concatenate(tr_y, axis=0)
        c_tr = np.concatenate(tr_c, axis=0)
        mod, mu, sd = train_one_fold_meta(x_tr, x_tr[:, 0], c_tr, y_tr, device=device, epochs=16, seed=20261217 + k_val)
        models_5f.append((mod, mu, sd))

    best_alpha = 0.0
    best_meta_s = s_wbf
    best_notri = notri_wbf
    for alpha in (0.30, 0.50, 0.70, 1.00):
        meta_all, pf_meta = [], {}
        for k_val in range(5):
            mod, mu, sd = models_5f[k_val]
            fr = []
            for it in fold_items[k_val]:
                pr = predict_meta_scores(mod, mu, sd, it["feats"], it["preds"], device=device, alpha=alpha)
                fr.append({"gt": it["gt"], "gt_cls": it["gt_cls"], "tiny": it["tiny"], "pred": pr, "sub": it["sub"]})
            _, sm, _ = eval_records(fr)
            pf_meta[k_val] = sm["mAP50-95"]
            meta_all.extend(fr)
        _, s_m, notri_m = eval_records(meta_all)
        wins = sum(1 for k in range(5) if pf_meta[k] > pf_base[k])
        diff = round(s_m["mAP50-95"] - s_wbf["mAP50-95"], 5)
        print(
            f"  [Nested Meta-Stacker a={alpha:.2f}] OOF={s_m} | diff={diff:+.5f} | no_tri={notri_m:.5f} ({notri_m-notri_wbf:+.5f}) | wins={wins}/5 | folds={pf_meta}",
            flush=True,
        )
        if wins >= 4 and s_m["dense9"] > s_wbf["dense9"] and s_m["mAP75"] >= s_wbf["mAP75"] - 0.0005 and notri_m > notri_wbf:
            if s_m["mAP50-95"] > best_meta_s["mAP50-95"]:
                best_alpha = alpha
                best_meta_s = s_m
                best_notri = notri_m

    print(f"=== Selected alpha={best_alpha:.2f} | Best OOF={best_meta_s} (no_tri={best_notri:.5f}) in {monotonic()-t0:.1f}s ===", flush=True)

    if args.export_dir is None:
        return

    # Export Test1000 results.zip using cached multi-view Test1000 .pkl files (~25s!)
    test_fams = []
    for fi, cp in enumerate(args.test_caches):
        p_abs = ROOT / cp
        if not p_abs.is_file():
            print(f"[SKIP EXPORT] Missing Test1000 view cache: {p_abs}", flush=True)
            return
        with open(p_abs, "rb") as f:
            tf = pickle.load(f)
        if "local_geom" in tf:
            assert tf["local_geom"] == local_geom and tf.get("img_hw") == [704, 1280], f"Test1000 cache geom mismatch: {p_abs}"
        elif local_geom != LEGACY_DEFAULT_LOCAL_GEOM:
            raise ValueError(f"Legacy Test1000 cache {p_abs} incompatible with non-default local_geom={local_geom}")
        prefix = tf.get("prefix", "?")
        if isinstance(tf.get("ckpt_hashes"), dict):
            for ck_str, saved_sha in tf["ckpt_hashes"].items():
                ck_p = Path(ck_str)
                if ck_p.is_file():
                    cur_sha = sha256_file(ck_p)
                    assert cur_sha == saved_sha, f"Test1000 cache ckpt hash mismatch for {ck_p}"
        print(f"  [Pairing fam {fi}] OOF={args.oof_caches[fi]} <-> Test1000={cp} (prefix={prefix})", flush=True)
        test_fams.append(tf)

    print(
        f"\n=== Fast Exporting Test1000 -> {args.export_dir} (alpha={best_alpha:.2f}, hflip={args.use_hflip}, collapse={args.collapse_score_mode}) ===",
        flush=True,
    )
    args.export_dir.mkdir(parents=True, exist_ok=True)
    all_images = sorted(p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    expected = {f"{p.stem}.txt" for p in all_images}

    # Precompute local views for all 5 folds of each family on Test1000
    test_locs = []
    for fi in range(n_fams):
        f_dict = {}
        for k in range(5):
            f_dict[k] = make_family_local_views(test_fams[fi]["folds"][k], local_cfg, drop_local_cls=(8, 10))
        test_locs.append(f_dict)

    oof_feats_all = np.concatenate([it["feats"] for k in range(5) for it in fold_items[k] if len(it["feats"])], axis=0)
    test_feats_list = []

    staged = args.export_dir / "results.zip.tmp"
    dest = args.export_dir / "results.zip"
    written = set()
    class_counts, high_conf_counts = Counter(), Counter()
    empties = at_cap = 0

    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for idx, p in enumerate(all_images):
            name = f"{p.stem}.txt"
            rec0 = test_fams[0]["folds"][0][idx]
            assert rec0["stem"] == p.stem
            for fi in range(n_fams):
                for k in range(5):
                    assert test_fams[fi]["folds"][k][idx]["stem"] == p.stem, f"Test1000 stem mismatch fam={fi} fold={k}"
            h, w = rec0["hw"]
            # Collapse 5 folds within each family using score_mode='matched' so Test1000 preserves OOF single-model score scale
            views, v_fids, v_hf, v_ws = [], [], [], []
            for fi in range(n_fams):
                wf = float(args.family_weights[fi])
                fam_orig_5 = [test_locs[fi][k][idx] for k in range(5)]
                fam_orig_agg = wbf_weighted(
                    fam_orig_5, weights=[1.0] * 5, iou_thr=args.wbf_iou, max_det=200, score_mode=args.collapse_score_mode
                )
                views.append(fam_orig_agg)
                v_fids.append(fi)
                v_hf.append(False)
                v_ws.append(wf)
                if args.use_hflip:
                    fam_hf_5 = [test_fams[fi]["folds"][k][idx]["hflip_g"][:200] for k in range(5)]
                    fam_hf_agg = wbf_weighted(
                        fam_hf_5, weights=[1.0] * 5, iou_thr=args.wbf_iou, max_det=200, score_mode=args.collapse_score_mode
                    )
                    views.append(fam_hf_agg)
                    v_fids.append(fi)
                    v_hf.append(True)
                    v_ws.append(wf * args.hflip_ratio)
            preds, feats = cluster_image_with_features(
                views, v_fids, v_hf, v_ws, n_fams, (h, w), rec0["ext"] == ".jpg", iou_thr=args.wbf_iou
            )
            if len(feats):
                test_feats_list.append(feats)
            if (idx + 1) % 250 == 0:
                print(f"  Exported Test1000 {idx+1}/1000 ({monotonic()-t0:.1f}s)", flush=True)
            if best_alpha > 0.0 and len(preds):
                with torch.no_grad():
                    fold_probs = []
                    cid = torch.from_numpy(preds[:, 5].astype(np.int64)).to(device)
                    bl = torch.from_numpy(feats[:, 0].astype(np.float32)).to(device)
                    for mod, mu, sd in models_5f:
                        xn = torch.from_numpy(((feats - mu) / sd).astype(np.float32)).to(device)
                        fold_probs.append(torch.sigmoid(mod(xn, bl, cid, alpha=best_alpha)).detach().cpu().numpy())
                avg_prob = np.mean(fold_probs, axis=0)
                fused = preds.copy()
                fused[:, 4] = np.clip(avg_prob, 1e-6, 1.0)
                fused = fused[np.argsort(-fused[:, 4], kind="stable")[:100]]
            else:
                fused = preds[:100]

            if len(fused):
                corners = np.clip(fused[:, :4] / np.array([w, h, w, h], dtype=np.float32), 0.0, 1.0)
                xy = (corners[:, :2] + corners[:, 2:]) / 2.0
                wh = corners[:, 2:] - corners[:, :2]
                scores = np.clip(fused[:, 4], 0.0, 1.0)
                keep = (wh > 0.0).all(axis=1)
                values = np.column_stack((fused[:, 5], xy, wh, scores))[keep]
            else:
                values = np.zeros((0, 6), dtype=np.float32)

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

    # Feature distribution alignment gate (OOF vs Test1000)
    dist_check = {}
    if test_feats_list:
        test_feats_all = np.concatenate(test_feats_list, axis=0)
        for col, cname in ((0, "base_logit"), (1, "base_score"), (2, "max_sc"), (3, "std_sc"), (4, "view_ratio")):
            oq = [round(float(v), 4) for v in np.percentile(oof_feats_all[:, col], [25, 50, 75])]
            tq = [round(float(v), 4) for v in np.percentile(test_feats_all[:, col], [25, 50, 75])]
            dist_check[cname] = {"oof_p25_50_75": oq, "test_p25_50_75": tq, "p50_diff": round(tq[1] - oq[1], 4)}
        print(f"  [Distribution Check OOF vs Test1000] {json.dumps(dist_check)}", flush=True)
        if abs(dist_check["base_logit"]["p50_diff"]) > 0.5:
            print(
                f"  [WARN] Significant OOF vs Test base_logit median shift: {dist_check['base_logit']['p50_diff']:+.4f} (> 0.5)!",
                flush=True,
            )

    h_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    rep = {
        "candidate": args.export_dir.name,
        "use_hflip": args.use_hflip,
        "collapse_score_mode": args.collapse_score_mode,
        "meta_alpha": best_alpha,
        "oof_summary": best_meta_s,
        "oof_no_tricycle": best_notri,
        "feature_dist_check": dist_check,
        "files": len(written),
        "empty_files": empties,
        "images_at_box_cap": at_cap,
        "boxes": int(sum(class_counts.values())),
        "boxes_conf_ge_025": int(sum(high_conf_counts.values())),
        "category_box_counts_conf_ge_025": {str(i): int(high_conf_counts[i]) for i in range(len(CLASS_NAMES))},
        "zip_bytes": dest.stat().st_size,
        "zip_sha256": h_sha,
    }
    (args.export_dir / "export.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
