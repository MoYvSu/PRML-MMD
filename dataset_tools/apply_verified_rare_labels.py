"""Materialize human-verified rare-class annotations from data/rare_review/candidates.json.

Never modifies original data/Train2000/labels. Writes clean isolated variants under
data/variants/<name>/ containing:
  - labels/: full 2,000-file Train2000 copy with ONLY human-approved missing/corrected rare GT applied
  - verified_test_cutouts.json: human-approved Test1000 rare boxes formatted for ThreeModalCopyPasteBank
  - summary.json: exact audit trail of every applied ID
"""

import argparse
import json
from pathlib import Path
import shutil

from multimodal_config import ROOT


def xyxy_to_yolo(xyxy: list[float], img_hw: list[int]) -> tuple[float, float, float, float]:
    h, w = float(img_hw[0]), float(img_hw[1])
    x1, y1, x2, y2 = xyxy
    cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
    cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
    bw = max(1e-4, min(1.0, (x2 - x1) / w))
    bh = max(1e-4, min(1.0, (y2 - y1) / h))
    return cx, cy, bw, bh


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/rare_review/candidates.json")
    ap.add_argument("--approved-file", type=Path, required=True, help="Text/JSON file listing approved candidate IDs")
    ap.add_argument("--variant-name", type=str, default="train2000_rare_human_v1")
    args = ap.parse_args()

    manifest = json.loads(args.candidates.read_text(encoding="utf-8"))
    raw = args.approved_file.read_text(encoding="utf-8").strip()
    if raw.startswith("[") or raw.startswith("{"):
        parsed = json.loads(raw)
        approved_ids = set(parsed if isinstance(parsed, list) else parsed.get("approved_ids", []))
    else:
        approved_ids = {tok.strip() for line in raw.splitlines() for tok in line.replace(",", " ").split() if tok.strip() and not tok.strip().startswith("#")}

    by_id = {}
    for section in ("train_missing", "test_rare"):
        for cname, items in manifest.get(section, {}).items():
            for it in items:
                by_id[it["id"]] = it

    unknown = sorted(approved_ids - set(by_id.keys()))
    if unknown:
        print(f"[WARN] Ignored {len(unknown)} unknown IDs: {unknown[:10]}")

    out_dir = ROOT / "data/variants" / args.variant_name
    lbl_out = out_dir / "labels"
    if lbl_out.exists():
        shutil.rmtree(lbl_out)
    shutil.copytree(ROOT / "data/Train2000/labels", lbl_out)

    train_applied = []
    test_cutouts = []

    for cid in sorted(approved_ids):
        if cid not in by_id:
            continue
        it = by_id[cid]
        if it["split"] == "Train2000":
            stem = Path(it["image"]).stem
            lbl_p = lbl_out / f"{stem}.txt"
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
            h, w = it["img_hw"]
            new_cx, new_cy, new_bw, new_bh = xyxy_to_yolo(it["xyxy"], it["img_hw"])

            # If approved as WRONG_GT? replacement, replace the overlapping wrong-class box in-place.
            replaced = False
            if it.get("tier") == "WRONG_GT?" and it.get("overlap_gt_xyxy") is not None:
                ov_cls = it["overlap_gt_cls"]
                ov_box = it["overlap_gt_xyxy"]
                new_lines = []
                for ln in lines:
                    parts = ln.split()
                    c = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    bx = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                    if (not replaced) and c == ov_cls and iou_xyxy(bx, ov_box) >= 0.85:
                        new_lines.append(f"{it['class_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        replaced = True
                    else:
                        new_lines.append(ln)
                lines = new_lines

            if not replaced:
                lines.append(f"{it['class_id']} {new_cx:.6f} {new_cy:.6f} {new_bw:.6f} {new_bh:.6f}")

            lbl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            train_applied.append({"id": cid, "image": it["image"], "class_id": it["class_id"], "replaced_wrong_gt": replaced})
        else:
            cx, cy, bw, bh = xyxy_to_yolo(it["xyxy"], it["img_hw"])
            x1, y1 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
            x2, y2 = min(1.0, cx + bw / 2), min(1.0, cy + bh / 2)
            test_cutouts.append({
                "id": cid,
                "img": it["image"],
                "cls": int(it["class_id"]),
                "xyxy_norm": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                "score": float(max(it.get("gdino_score", 0.0), it.get("dfine_score", 0.0))),
            })

    (out_dir / "verified_test_cutouts.json").write_text(json.dumps(test_cutouts, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "variant_name": args.variant_name,
        "train_patches_applied": len(train_applied),
        "test_cutouts_verified": len(test_cutouts),
        "train_details": train_applied,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Materialized {out_dir}: train_patches={len(train_applied)}, test_cutouts={len(test_cutouts)}")


if __name__ == "__main__":
    main()
