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
    args = ap.parse_args()

    lbl_dir = args.out_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_by_stem = {p.stem: p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png")}

    kept_imgs = []
    cc = Counter()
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
                if sc >= args.conf_thr:
                    rows.append(f"{c} {cx} {cy} {bw} {bh}")
                    cc[c] += 1
                    total_boxes += 1
            if rows:
                (lbl_dir / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
                kept_imgs.append(str(p.resolve()))

    list_path = args.out_dir / "extra_images.txt"
    list_path.write_text("\n".join(kept_imgs) + "\n", encoding="utf-8")
    meta = {
        "source_zip": str(args.zip_path),
        "conf_thr": args.conf_thr,
        "images": len(kept_imgs),
        "boxes": total_boxes,
        "per_class": {CLASS_NAMES[i]: int(cc[i]) for i in range(len(CLASS_NAMES))},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
