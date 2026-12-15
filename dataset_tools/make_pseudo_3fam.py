"""Build high-precision 3-family (ViT + 2x CNN, 15-model) Test1000 consensus pseudo-label variant
under data/variants/pseudo_3fam_cv15_c045/ (strictly following AGENTS.md layout).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from multimodal_config import ROOT
from train_prml_dfine_3modal import CLASS_NAMES, DEFAULT_TEST_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-path", type=Path, default=ROOT / "results/1214_3family_cv15_wbf/results.zip")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/variants/pseudo_3fam_cv15_c045")
    ap.add_argument("--conf-thr", type=float, default=0.45)
    ap.add_argument("--per-class-thr", type=Path, default=None, help="Optional JSON mapping class_id or class_name -> conf threshold.")
    args = ap.parse_args()

    cls_thr = {i: float(args.conf_thr) for i in range(len(CLASS_NAMES))}
    if args.per_class_thr is not None:
        raw_thr = json.loads(args.per_class_thr.read_text(encoding="utf-8"))
        name_to_id = {n: i for i, n in enumerate(CLASS_NAMES)}
        for k, v in raw_thr.items():
            ci = int(k) if str(k).isdigit() else name_to_id[str(k)]
            cls_thr[ci] = float(v)

    print(
        "[WARN] Pseudo-labels generated from a multi-fold CV ensemble carry cross-fold teacher leakage "
        "if evaluated on any fold whose validation images trained part of the ensemble. "
        "Also inspect per-class drop rates vs conf>=0.25 below to avoid false-negative background poisoning.",
        flush=True,
    )

    lbl_dir = args.out_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_by_stem = {p.stem: p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png")}

    kept_imgs = []
    cc = Counter()
    cc_ge25 = Counter()
    total_boxes = 0
    with ZipFile(args.zip_path) as zf:
        for nm in sorted(zf.namelist()):
            stem = Path(nm).stem
            p = img_by_stem.get(stem)
            if p is None:
                continue
            rows = []
            for ln in zf.read(nm).decode("utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) != 6:
                    continue
                c, cx, cy, bw, bh, sc = int(parts[0]), parts[1], parts[2], parts[3], parts[4], float(parts[5])
                if sc >= 0.25:
                    cc_ge25[c] += 1
                if sc >= cls_thr[c]:
                    rows.append(f"{c} {cx} {cy} {bw} {bh}")
                    cc[c] += 1
                    total_boxes += 1
            if rows:
                (lbl_dir / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
                kept_imgs.append(str(p.resolve()))

    list_path = args.out_dir / "extra_images.txt"
    list_path.write_text("\n".join(kept_imgs) + "\n", encoding="utf-8")
    drop_vs_025 = {
        CLASS_NAMES[i]: round(1.0 - (cc[i] / max(1, cc_ge25[i])), 3) if cc_ge25[i] else 0.0
        for i in range(len(CLASS_NAMES))
    }
    meta = {
        "source_zip": str(args.zip_path),
        "conf_thr": args.conf_thr,
        "per_class_thr": {CLASS_NAMES[i]: cls_thr[i] for i in range(len(CLASS_NAMES))},
        "images": len(kept_imgs),
        "boxes": total_boxes,
        "boxes_conf_ge_025": int(sum(cc_ge25.values())),
        "per_class": {CLASS_NAMES[i]: int(cc[i]) for i in range(len(CLASS_NAMES))},
        "per_class_conf_ge_025": {CLASS_NAMES[i]: int(cc_ge25[i]) for i in range(len(CLASS_NAMES))},
        "dropped_ratio_vs_025": drop_vs_025,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
