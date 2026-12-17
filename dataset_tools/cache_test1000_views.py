"""Fast multi-threaded Test1000 multi-view prediction cache builder.

Saves runs/<prefix>_oof/test1000_views_swa_k200.pkl with exact schema parity to oof_cache_swa_k200.pkl:
  {
    "ckpt_hashes": {ckpt_path: sha256, ...},
    "folds": {
      0: [{"stem", "ext", "sub", "hw", "orig_g", "hflip_g", "lmap"}, ... 1000 items],
      ...
      4: [...]
    }
  }
Once cached, ANY ensemble combination / HFlip TTA / selective local-tile / Stage-2 Meta-Stacker exports
results.zip in ~20 seconds on CPU with zero repeated GPU inference.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
from time import monotonic

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from dataset_tools.stage1_oof_cache_and_export import LEGACY_DEFAULT_LOCAL_GEOM, flip_boxes_x, local_cfg_geometry
from prml.multimodal_dfine import build_multimodal_dfine, read_three_modal_arrays
from train_prml_deimv2_rgbir import DEFAULT_DEIMV2_WEIGHTS, build_multimodal_deimv2
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_TEST_DIR,
    DEFAULT_WEIGHTS,
    _box_area,
    _cell_index,
    _tile_rects,
    pack_three_modal_tensor,
    predict_batch,
)
from train_prml_mmgdino_3modal import image_subdomain


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def infer_test_views_fast(
    model: torch.nn.Module,
    label: str,
    img_paths: list[Path],
    local_cfg: dict,
    img_hw: tuple[int, int] = (704, 1280),
    batch_size: int = 8,
    cand_k: int = 200,
    io_workers: int = 6,
) -> list[dict]:
    h_in, w_in = img_hw
    g = int(local_cfg["grid"])
    fw, fh = float(local_cfg["fw"]), float(local_cfg["fh"])
    p_rules = local_cfg["params"]
    edge_margin = 8
    out_recs = []
    tiles_total = 0
    t0 = monotonic()

    def _load_one(p: Path):
        rgb, ir, d = read_three_modal_arrays(p, include_raw_int=False)
        t = pack_three_modal_tensor(rgb, ir, d, h_in, w_in)
        return p, rgb, ir, d, rgb.shape[:2], t

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for start in range(0, len(img_paths), batch_size):
            chunk = img_paths[start : start + batch_size]
            loaded = list(pool.map(_load_one, chunk))
            shapes = [item[4] for item in loaded]
            tensors = [item[5] for item in loaded]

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
                    _, rgb, ir, d, _, _ = loaded[bi]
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

            for (p, _, _, _, (h, w), _), og, hg, lmap in zip(loaded, orig_g, hflip_g, lmaps):
                out_recs.append(
                    {
                        "stem": p.stem,
                        "ext": p.suffix.lower(),
                        "sub": image_subdomain(p),
                        "hw": (h, w),
                        "orig_g": og.astype(np.float32),
                        "hflip_g": hg.astype(np.float32),
                        "lmap": lmap,
                    }
                )

    print(f"  [Test1000 Cached] {label}: 1000 imgs, tiles={tiles_total} ({monotonic()-t0:.1f}s)", flush=True)
    return out_recs


def cache_one_family(
    prefix: str,
    kind: str,
    all_images: list[Path],
    local_cfg: dict,
    local_cfg_sha: str,
    batch_size: int,
) -> Path:
    cache_path = ROOT / f"runs/{prefix}_oof/test1000_views_swa_k200.pkl"
    ckpts = [ROOT / f"runs/{prefix}_f{k}/weights/swa.pt" for k in range(5)]
    hashes = {str(cp): sha256_file(cp) for cp in ckpts}
    local_geom = local_cfg_geometry(local_cfg)
    stems_sha = hashlib.sha256("\n".join(p.stem for p in all_images).encode("utf-8")).hexdigest()

    if cache_path.is_file():
        try:
            with open(cache_path, "rb") as f:
                old = pickle.load(f)
            geom_ok = (
                old.get("local_geom") == local_geom and old.get("img_hw") == [704, 1280] and old.get("stems_sha256") == stems_sha
                if "local_geom" in old
                else (local_geom == LEGACY_DEFAULT_LOCAL_GEOM)
            )
            if old.get("ckpt_hashes") == hashes and len(old.get("folds", {})) == 5 and geom_ok:
                tag = "" if "local_geom" in old else " [legacy schema-1, default local_geom]"
                print(f"[SKIP] Valid Test1000 view cache already exists{tag}: {cache_path}", flush=True)
                return cache_path
        except Exception:
            pass

    folds = {}
    for k, cp in enumerate(ckpts):
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict") or ck.get("model") or ck
        if kind == "deimv2":
            model = build_multimodal_deimv2(DEFAULT_DEIMV2_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None)
        elif kind == "lwdetr":
            from train_prml_lwdetr_rgbir import DEFAULT_LWDETR_WEIGHTS, build_multimodal_lwdetr

            model = build_multimodal_lwdetr(DEFAULT_LWDETR_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None)
        else:
            arch = ck.get("arch", "rgbir_dual")
            model = build_multimodal_dfine(DEFAULT_WEIGHTS, num_labels=len(CLASS_NAMES), warm_map=None, arch=arch)
        model.load_state_dict(sd, strict=True)
        model.cuda().eval()
        folds[k] = infer_test_views_fast(model, f"{prefix}_f{k}", all_images, local_cfg, batch_size=batch_size)
        del model
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(
            {
                "schema": 2,
                "prefix": prefix,
                "kind": kind,
                "ckpt_hashes": hashes,
                "local_cfg_sha256": local_cfg_sha,
                "local_geom": local_geom,
                "img_hw": [704, 1280],
                "stems_sha256": stems_sha,
                "folds": folds,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp.replace(cache_path)
    print(f"Saved Test1000 multi-view cache -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return cache_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--families",
        nargs="+",
        default=["1211_rgbir_cv5:dfine", "1213_obj365_rgbir:dfine", "1214_deimv2_rgbir:deimv2"],
        help="List of prefix:kind pairs (kind in dfine, deimv2, lwdetr).",
    )
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    local_cfg_raw = (ROOT / "config/infer/local_g3_42x45.json").read_text(encoding="utf-8")
    local_cfg = json.loads(local_cfg_raw)
    local_cfg_sha = hashlib.sha256(local_cfg_raw.encode("utf-8")).hexdigest()
    all_images = sorted(p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    assert len(all_images) == 1000

    for spec in args.families:
        prefix, kind = spec.split(":", 1)
        cache_one_family(prefix, kind, all_images, local_cfg, local_cfg_sha, batch_size=args.batch)


if __name__ == "__main__":
    main()
