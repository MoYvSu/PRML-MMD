"""Import one or more human-edited LabelMe folders into an isolated training variant under
data/variants/<variant_name>/.

Strictly for training data only (never injected into submission outputs).
Auto-resolves each image to Train2000 or Test1000 by filename; when multiple packs contain the
same image, later pack directories override earlier ones.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from multimodal_config import ROOT

LABEL_TO_ID = {
    "person": 0, "0": 0,
    "boat": 1, "1": 1,
    "animal": 2, "2": 2,
    "seat": 3, "chair": 3, "bench": 3, "3": 3,
    "sign": 4, "4": 4,
    "bicycle": 5, "bike": 5, "5": 5,
    "car": 6, "6": 6,
    "ball": 7, "7": 7,
    "light": 8, "8": 8,
    "garbage_can": 9, "garbage can": 9, "trash_can": 9, "trash can": 9, "9": 9,
    "uav": 10, "drone": 10, "10": 10,
    "tricycle": 11, "11": 11,
}
ID_TO_NAME = [
    "person", "boat", "animal", "seat", "sign", "bicycle",
    "car", "ball", "light", "garbage_can", "uav", "tricycle",
]


def parse_labelme_json(json_path: Path) -> tuple[str, list[tuple[int, float, float, float, float]], list[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    img_name = Path(str(data.get("imagePath") or f"{json_path.stem}.png")).name
    h = float(data["imageHeight"])
    w = float(data["imageWidth"])
    boxes = []
    unknown = []
    for sh in data.get("shapes", []):
        raw_lbl = str(sh.get("label", "")).strip().lower()
        if raw_lbl not in LABEL_TO_ID:
            unknown.append(f"{json_path.name}:{raw_lbl}")
            continue
        cid = LABEL_TO_ID[raw_lbl]
        pts = sh.get("points", [])
        if len(pts) < 2:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x1 = max(0.0, min(w, min(xs)))
        y1 = max(0.0, min(h, min(ys)))
        x2 = max(0.0, min(w, max(xs)))
        y2 = max(0.0, min(h, max(ys)))
        if (x2 - x1) < 1.5 or (y2 - y1) < 1.5:
            continue
        cx = ((x1 + x2) * 0.5) / w
        cy = ((y1 + y2) * 0.5) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        boxes.append((cid, cx, cy, bw, bh))
    return img_name, boxes, unknown


def load_yolo_counts(lbl_path: Path) -> Counter:
    c = Counter()
    if not lbl_path.exists():
        return c
    for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines():
        ps = ln.strip().split()
        if len(ps) >= 5:
            c[int(ps[0])] += 1
    return c


def write_yolo_txt(dst: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in boxes]
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pack-dirs",
        type=Path,
        nargs="+",
        default=[ROOT / "data/labelme_rare_pack"],
        help="One or more LabelMe folders; later folders override earlier ones on duplicate images",
    )
    ap.add_argument("--variant-name", type=str, default="human_rare_v2")
    args = ap.parse_args()

    train_vis = {p.name: p for p in (ROOT / "data/Train2000/visible").iterdir() if p.is_file()}
    test_vis = {p.name: p for p in (ROOT / "data/Test1000/visible").iterdir() if p.is_file()}

    # Collect all JSONs in order (later packs override earlier ones on same image)
    by_img: dict[str, tuple[str, Path, str]] = {}
    skipped_meta = []
    for pdir in args.pack_dirs:
        pack_tag = pdir.name
        for jp in sorted(pdir.glob("*.json")):
            if jp.name.lower() in {"manifest.json", "summary.json", "candidates.json"}:
                skipped_meta.append(str(jp))
                continue
            data = json.loads(jp.read_text(encoding="utf-8"))
            if "shapes" not in data or "imageHeight" not in data:
                skipped_meta.append(str(jp))
                continue
            img_name = Path(str(data.get("imagePath") or f"{jp.stem}.png")).name
            if img_name not in train_vis and img_name not in test_vis:
                # Fallback by stem match (.png or .jpg)
                for ext in (".png", ".jpg"):
                    cand_fn = f"{jp.stem}{ext}"
                    if cand_fn in train_vis or cand_fn in test_vis:
                        img_name = cand_fn
                        break
            if img_name in train_vis:
                split = "Train2000"
            elif img_name in test_vis:
                split = "Test1000"
            else:
                raise FileNotFoundError(f"Could not resolve {jp} (imagePath={img_name}) in Train2000 or Test1000")
            by_img[img_name] = (split, jp, pack_tag)

    out_dir = ROOT / "data/variants" / args.variant_name
    train_lbl_out = out_dir / "train_labels"
    test_lbl_out = out_dir / "test_extra_labels"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(ROOT / "data/Train2000/labels", train_lbl_out)
    test_lbl_out.mkdir(parents=True, exist_ok=True)

    unknown_all = []
    train_before_cls = Counter()
    train_after_cls = Counter()
    test_cls = Counter()
    test_cls_by_ext = {".png": Counter(), ".jpg": Counter()}
    test_extra_paths = []
    test_rare_cutouts = []
    train_reviewed = 0
    train_changed = 0
    test_files = 0
    per_pack_counts = Counter()

    for img_name in sorted(by_img.keys()):
        split, jp, pack_tag = by_img[img_name]
        per_pack_counts[(pack_tag, split)] += 1
        _, boxes, unk = parse_labelme_json(jp)
        unknown_all.extend(unk)

        if split == "Train2000":
            train_reviewed += 1
            dst_lbl = train_lbl_out / f"{Path(img_name).stem}.txt"
            before = load_yolo_counts(dst_lbl)
            after = Counter(b[0] for b in boxes)
            train_before_cls.update(before)
            train_after_cls.update(after)
            if before != after:
                train_changed += 1
            write_yolo_txt(dst_lbl, boxes)
        else:
            test_files += 1
            dst_lbl = test_lbl_out / f"{Path(img_name).stem}.txt"
            write_yolo_txt(dst_lbl, boxes)
            test_extra_paths.append(img_name)
            ext = Path(img_name).suffix.lower()
            for c, cx, cy, bw, bh in boxes:
                test_cls[c] += 1
                if ext in test_cls_by_ext:
                    test_cls_by_ext[ext][c] += 1
                # Cutout bank for .png rare classes (tricycle, ball, png-uav, boat, garbage_can)
                if ext == ".png" and c in (1, 7, 9, 10, 11):
                    x1 = max(0.0, cx - bw / 2.0)
                    y1 = max(0.0, cy - bh / 2.0)
                    x2 = min(1.0, cx + bw / 2.0)
                    y2 = min(1.0, cy + bh / 2.0)
                    test_rare_cutouts.append({
                        "img": img_name,
                        "cls": int(c),
                        "xyxy_norm": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                        "score": 1.0,
                    })

    if unknown_all:
        print(f"[ERROR] Found {len(unknown_all)} unknown labels: {unknown_all}")
        raise SystemExit(1)

    (out_dir / "test_extra_filenames.txt").write_text("\n".join(test_extra_paths) + "\n", encoding="utf-8")
    local_paths = [str((ROOT / "data/Test1000/visible" / fn).as_posix()) for fn in test_extra_paths]
    (out_dir / "test_extra_list.txt").write_text("\n".join(local_paths) + "\n", encoding="utf-8")
    (out_dir / "test_rare_cutouts.json").write_text(json.dumps(test_rare_cutouts, indent=2), encoding="utf-8")

    diff_by_cls = {
        ID_TO_NAME[c]: {
            "train_before": int(train_before_cls[c]),
            "train_after": int(train_after_cls[c]),
            "train_delta": int(train_after_cls[c] - train_before_cls[c]),
            "test_total": int(test_cls[c]),
            "test_png": int(test_cls_by_ext[".png"][c]),
            "test_jpg": int(test_cls_by_ext[".jpg"][c]),
        }
        for c in range(12)
    }
    summary = {
        "variant_name": args.variant_name,
        "pack_dirs": [str(p) for p in args.pack_dirs],
        "per_pack_counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(per_pack_counts.items())},
        "train_files_reviewed": train_reviewed,
        "train_files_count_changed": train_changed,
        "test_files_annotated": test_files,
        "test_png_files": sum(1 for fn in test_extra_paths if fn.lower().endswith(".png")),
        "test_jpg_files": sum(1 for fn in test_extra_paths if fn.lower().endswith(".jpg")),
        "test_total_boxes": int(sum(test_cls.values())),
        "test_rare_cutouts": len(test_rare_cutouts),
        "per_class": diff_by_cls,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Imported merged LabelMe packs -> {out_dir}")
    print(f"  Pack breakdown: {summary['per_pack_counts']}")
    print(f"  Train2000: {train_reviewed} reviewed ({train_changed} count-changed)")
    print(
        f"  Test1000:  {test_files} annotated (png={summary['test_png_files']}, jpg={summary['test_jpg_files']}) | "
        f"{summary['test_total_boxes']} boxes | {len(test_rare_cutouts)} .png rare cutouts"
    )
    print("  Per-class breakdown:")
    for cname, row in diff_by_cls.items():
        print(
            f"    {cname:12s}: Train {row['train_before']:3d} -> {row['train_after']:3d} ({row['train_delta']:+3d}) | "
            f"Test total={row['test_total']:3d} (png={row['test_png']:3d}, jpg={row['test_jpg']:3d})"
        )


if __name__ == "__main__":
    main()
