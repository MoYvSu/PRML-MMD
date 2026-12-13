"""Mine ultra-rare class candidates across Train2000 (missing/wrong GT) and Test1000
using open-vocabulary MM-GroundingDINO-Large-All + our 0.574 3-modal D-FINE-XLarge.

Focuses on the 4 highest-leverage ultra-rare macro-mAP targets:
  - cls 11: tricycle (only 25 Train GT)
  - cls 7:  ball (only 89 Train GT, tiny)
  - cls 10: uav in .png domain only (only 13 Train .png GT)
  - cls 1:  boat (only 135 Train GT)

Outputs structured JSON + annotated visual contact sheets for rapid human verification.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, MMGroundingDinoForObjectDetection

from multimodal_config import ROOT

TARGET_CLASSES = {
    11: "tricycle",
    7: "ball",
    10: "uav_png",
    1: "boat",
}

# Focused open-vocab prompts per rare target
RARE_PROMPTS = [
    ("tricycle", 11),
    ("three-wheeler", 11),
    ("auto rickshaw", 11),
    ("motorized tricycle", 11),
    ("cargo tricycle", 11),
    ("sports ball", 7),
    ("soccer ball", 7),
    ("basketball", 7),
    ("volleyball", 7),
    ("football", 7),
    ("drone", 10),
    ("quadcopter", 10),
    ("boat", 1),
    ("sailboat", 1),
    ("kayak", 1),
]

THRESH_GDINO = {11: 0.25, 7: 0.30, 10: 0.25, 1: 0.35}
THRESH_DFINE = {11: 0.20, 7: 0.25, 10: 0.20, 1: 0.35}


def box_iou_np(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    u = aa + ab - inter
    return inter / u if u > 0.0 else 0.0


def load_gt_xyxy(img_path: Path):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if not lbl.exists():
        return (h, w), []
    rows = []
    for line in lbl.read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, cx - bw / 2) * w
        y1 = max(0.0, cy - bh / 2) * h
        x2 = min(1.0, cx + bw / 2) * w
        y2 = min(1.0, cy + bh / 2) * h
        rows.append((c, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return (h, w), rows


def load_zip_preds(zip_path: Path, img_dir: Path) -> dict[str, list[tuple[int, float, np.ndarray]]]:
    """Load predictions from a submission results.zip (normalized xywh or pixel? Auto-detect)."""
    out = defaultdict(list)
    if not zip_path.exists():
        return out
    size_cache = {}
    with ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            stem = Path(name).stem
            # Find matching image to get (h, w)
            img_p = None
            for ext in (".png", ".jpg"):
                cand = img_dir / f"{stem}{ext}"
                if cand.exists():
                    img_p = cand
                    break
            if img_p is None:
                continue
            if img_p.suffix.lower() == ".jpg":
                continue  # All 4 ultra-rare targets are .png-only (uav in .jpg already has 191 Train GT)
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            size_cache[stem] = (h, w)
            txt = zf.read(name).decode("utf-8", errors="ignore").strip()
            if not txt:
                continue
            for line in txt.splitlines():
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                c = int(parts[0])
                if c not in TARGET_CLASSES:
                    continue
                cx, cy, bw, bh, conf = map(float, parts[1:6])
                if conf < THRESH_DFINE[c]:
                    continue
                x1 = max(0.0, cx - bw / 2) * w
                y1 = max(0.0, cy - bh / 2) * h
                x2 = min(1.0, cx + bw / 2) * w
                y2 = min(1.0, cy + bh / 2) * h
                out[img_p.name].append((c, conf, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return out


def run_mmgdino_rare_scan(img_paths: list[Path], weights_dir: Path, desc: str) -> dict[str, list[tuple[int, float, str, np.ndarray]]]:
    print(f"\n=== Running MM-GroundingDINO-Large rare scan on {desc} ({len(img_paths)} .png images) ===", flush=True)
    t0 = monotonic()
    processor = AutoProcessor.from_pretrained(str(weights_dir))
    model = MMGroundingDinoForObjectDetection.from_pretrained(str(weights_dir)).cuda().eval()
    text_labels = [[t for t, _ in RARE_PROMPTS]]
    term_to_cls = {t: c for t, c in RARE_PROMPTS}

    preds: dict[str, list[tuple[int, float, str, np.ndarray]]] = defaultdict(list)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, p in enumerate(img_paths):
            img = Image.open(p).convert("RGB")
            ow, oh = img.size
            inputs = processor(images=img, text=text_labels, return_tensors="pt").to("cuda")
            outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs, threshold=0.22, text_threshold=0.20, target_sizes=[(oh, ow)], text_labels=text_labels
            )[0]
            scores = res["scores"].float().cpu().numpy()
            boxes = res["boxes"].float().cpu().numpy()
            labels = res["text_labels"]

            # Per-class NMS 0.55 to collapse synonym prompts (e.g. tricycle + three-wheeler)
            raw_by_cls = defaultdict(list)
            for sc, bx, lb in zip(scores, boxes, labels):
                lbl = str(lb).strip().lower()
                cid = term_to_cls.get(lbl, None)
                if cid is None:
                    for t, c in RARE_PROMPTS:
                        if t in lbl:
                            cid = c
                            break
                if cid is None or float(sc) < THRESH_GDINO[cid]:
                    continue
                # Sanity box size filter (reject giant full-frame false boxes)
                bw = max(0.0, float(bx[2] - bx[0])) / ow
                bh = max(0.0, float(bx[3] - bx[1])) / oh
                if bw * bh > 0.65 or bw < 0.003 or bh < 0.003:
                    continue
                raw_by_cls[cid].append((float(sc), lbl, bx.astype(np.float32)))

            for cid, items in raw_by_cls.items():
                items.sort(key=lambda x: -x[0])
                kept = []
                for sc, lbl, bx in items:
                    if all(box_iou_np(bx, kb) < 0.55 for _, _, kb in kept):
                        kept.append((sc, lbl, bx))
                for sc, lbl, bx in kept:
                    preds[p.name].append((cid, sc, lbl, bx))

            if (i + 1) % 300 == 0 or (i + 1) == len(img_paths):
                print(f"  [{desc}] {i+1}/{len(img_paths)} ({monotonic()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    return preds


def make_contact_sheets(candidates: list[dict], img_dir: Path, out_dir: Path, prefix: str, cols: int = 4, rows: int = 4):
    """Draw clean zoomed+context contact sheets (max cols*rows per sheet)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 460, 340
    per_page = cols * rows
    sheets = []
    for page_idx in range(0, len(candidates), per_page):
        batch = candidates[page_idx : page_idx + per_page]
        canvas = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)
        for k, cand in enumerate(batch):
            r, c = divmod(k, cols)
            y0, x0 = r * cell_h, c * cell_w
            img = cv2.imread(str(img_dir / cand["image"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            bx1, by1, bx2, by2 = cand["xyxy"]
            bw = max(8.0, bx2 - bx1)
            bh = max(8.0, by2 - by1)
            # Crop with generous context (minimum 220px square-ish window)
            pad_x = max(bw * 1.4, 110.0)
            pad_y = max(bh * 1.4, 85.0)
            cx1 = int(max(0, round(bx1 - pad_x)))
            cy1 = int(max(0, round(by1 - pad_y)))
            cx2 = int(min(iw, round(bx2 + pad_x)))
            cy2 = int(min(ih, round(by2 + pad_y)))
            crop = img[cy1:cy2, cx1:cx2].copy()
            # Draw target box in bright red on crop
            rx1 = int(round(bx1 - cx1))
            ry1 = int(round(by1 - cy1))
            rx2 = int(round(bx2 - cx1))
            ry2 = int(round(by2 - cy1))
            cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
            # Also draw any overlapping existing GT in green (for Train2000)
            if cand.get("overlap_gt_xyxy"):
                gx1, gy1, gx2, gy2 = cand["overlap_gt_xyxy"]
                cv2.rectangle(
                    crop,
                    (int(round(gx1 - cx1)), int(round(gy1 - cy1))),
                    (int(round(gx2 - cx1)), int(round(gy2 - cy1))),
                    (0, 255, 0),
                    2,
                )

            # Resize crop to fit cell_w x (cell_h - 42)
            avail_h = cell_h - 44
            ch, cw = crop.shape[:2]
            scale = min((cell_w - 8) / max(1, cw), (avail_h - 4) / max(1, ch))
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            crop_res = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            ox = x0 + (cell_w - nw) // 2
            oy = y0 + 42 + (avail_h - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = crop_res

            # Header bar with ID, image, class, scores
            hdr_color = (25, 95, 25) if cand.get("tier") == "BOTH" else ((120, 60, 20) if cand.get("tier") == "GDINO_ONLY" else (80, 40, 100))
            cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + cell_w - 2, y0 + 40), hdr_color, -1)
            line1 = f"{cand['id']} | {cand['image']} | {cand['class_name']} [{cand['tier']}]"
            line2 = f"GDINO={cand['gdino_score']:.2f}({cand.get('gdino_term','')}) DFINE={cand['dfine_score']:.2f} {int(bw)}x{int(bh)}px"
            if cand.get("overlap_gt_cls") is not None:
                line2 += f" | GT={cand['overlap_gt_cls']}"
            cv2.putText(canvas, line1[:56], (x0 + 6, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, line2[:62], (x0 + 6, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 200), 1, cv2.LINE_AA)

        out_p = out_dir / f"{prefix}_p{page_idx // per_page + 1:02d}.jpg"
        cv2.imwrite(str(out_p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheets.append(str(out_p))
    return sheets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-gdino", type=Path, default=ROOT.parent / "weights/mm-grounding-dino-large-all")
    ap.add_argument("--test-dfine-zip", type=Path, default=ROOT / "results/1209_planA/results.zip")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/rare_review")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_vis = ROOT / "data/Train2000/visible"
    test_vis = ROOT / "data/Test1000/visible"

    train_pngs = sorted(p for p in train_vis.iterdir() if p.suffix.lower() == ".png")
    test_pngs = sorted(p for p in test_vis.iterdir() if p.suffix.lower() == ".png")

    # 1. Scan Train2000 (.png) with MM-GroundingDINO-Large to catch missed/mislabeled ultra-rare objects
    train_gdino = run_mmgdino_rare_scan(train_pngs, args.weights_gdino, "Train2000")
    train_cands_by_cls = defaultdict(list)
    for p in train_pngs:
        if p.name not in train_gdino:
            continue
        (oh, ow), gts = load_gt_xyxy(p)
        for cid, sc, term, bx in train_gdino[p.name]:
            # Skip if already labeled with the same class
            same_iou = max((box_iou_np(bx, gb) for gc, gb in gts if gc == cid), default=0.0)
            if same_iou >= 0.35:
                continue
            # Check if overlaps another class (potential wrong-class label!)
            best_other_iou, best_other_cls, best_other_box = 0.0, None, None
            for gc, gb in gts:
                if gc == cid:
                    continue
                iou = box_iou_np(bx, gb)
                if iou > best_other_iou:
                    best_other_iou, best_other_cls, best_other_box = iou, gc, gb.tolist()
            train_cands_by_cls[cid].append({
                "split": "Train2000",
                "image": p.name,
                "img_hw": [oh, ow],
                "class_id": cid,
                "class_name": TARGET_CLASSES[cid],
                "tier": "WRONG_GT?" if best_other_iou >= 0.45 else "MISSING_GT",
                "gdino_score": round(sc, 4),
                "gdino_term": term,
                "dfine_score": 0.0,
                "xyxy": [round(float(v), 1) for v in bx],
                "overlap_gt_cls": best_other_cls if best_other_iou >= 0.45 else None,
                "overlap_gt_iou": round(best_other_iou, 3) if best_other_iou >= 0.45 else 0.0,
                "overlap_gt_xyxy": [round(float(v), 1) for v in best_other_box] if best_other_iou >= 0.45 else None,
            })

    # 2. Scan Test1000 (.png) with MM-GroundingDINO-Large + merge with 0.574 D-FINE predictions
    test_gdino = run_mmgdino_rare_scan(test_pngs, args.weights_gdino, "Test1000")
    test_dfine = load_zip_preds(args.test_dfine_zip, test_vis)
    print(f"Loaded 0.574 D-FINE Test1000 rare preds across {len(test_dfine)} .png images", flush=True)

    test_cands_by_cls = defaultdict(list)
    for p in test_pngs:
        g_list = test_gdino.get(p.name, [])
        d_list = test_dfine.get(p.name, [])
        if not g_list and not d_list:
            continue
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        oh, ow = bgr.shape[:2]
        for cid in TARGET_CLASSES:
            gc = [(sc, term, bx) for c, sc, term, bx in g_list if c == cid]
            dc = [(sc, bx) for c, sc, bx in d_list if c == cid]
            used_d = set()
            for gsc, term, gbx in gc:
                best_j, best_iou = -1, 0.0
                for j, (dsc, dbx) in enumerate(dc):
                    if j in used_d:
                        continue
                    iou = box_iou_np(gbx, dbx)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j >= 0 and best_iou >= 0.40:
                    used_d.add(best_j)
                    dsc, dbx = dc[best_j]
                    # Prefer D-FINE tight localized box when both agree
                    box_use = dbx if dsc >= 0.35 else gbx
                    test_cands_by_cls[cid].append({
                        "split": "Test1000", "image": p.name, "img_hw": [oh, ow],
                        "class_id": cid, "class_name": TARGET_CLASSES[cid],
                        "tier": "BOTH", "gdino_score": round(gsc, 4), "gdino_term": term,
                        "dfine_score": round(dsc, 4), "xyxy": [round(float(v), 1) for v in box_use],
                    })
                else:
                    test_cands_by_cls[cid].append({
                        "split": "Test1000", "image": p.name, "img_hw": [oh, ow],
                        "class_id": cid, "class_name": TARGET_CLASSES[cid],
                        "tier": "GDINO_ONLY", "gdino_score": round(gsc, 4), "gdino_term": term,
                        "dfine_score": 0.0, "xyxy": [round(float(v), 1) for v in gbx],
                    })
            for j, (dsc, dbx) in enumerate(dc):
                if j in used_d:
                    continue
                if dsc >= max(0.30, THRESH_DFINE[cid]):
                    test_cands_by_cls[cid].append({
                        "split": "Test1000", "image": p.name, "img_hw": [oh, ow],
                        "class_id": cid, "class_name": TARGET_CLASSES[cid],
                        "tier": "DFINE_ONLY", "gdino_score": 0.0, "gdino_term": "",
                        "dfine_score": round(dsc, 4), "xyxy": [round(float(v), 1) for v in dbx],
                    })

    # Assign clean IDs, rank by priority, save JSON + contact sheets
    manifest = {"train_missing": {}, "test_rare": {}}
    print("\n=== SUMMARY OF ULTRA-RARE CANDIDATES ===")
    for cid, cname in TARGET_CLASSES.items():
        # Train2000 missing/wrong
        tr = sorted(train_cands_by_cls[cid], key=lambda x: (-int(x["tier"] == "WRONG_GT?"), -x["gdino_score"]))
        tr = tr[:64]  # top 64 per class
        for idx, item in enumerate(tr, 1):
            item["id"] = f"TR_{cname[:3].upper()}_{idx:03d}"
        manifest["train_missing"][cname] = tr
        sheets_tr = make_contact_sheets(tr, train_vis, out_dir / "sheets", f"train_{cname}")

        # Test1000 rare (prioritize BOTH, then high-score GDINO_ONLY rescued, then DFINE_ONLY)
        tier_rank = {"BOTH": 0, "GDINO_ONLY": 1, "DFINE_ONLY": 2}
        te = sorted(
            test_cands_by_cls[cid],
            key=lambda x: (tier_rank[x["tier"]], -max(x["gdino_score"], x["dfine_score"])),
        )
        te = te[:80]  # top 80 per class
        for idx, item in enumerate(te, 1):
            item["id"] = f"TE_{cname[:3].upper()}_{idx:03d}"
        manifest["test_rare"][cname] = te
        sheets_te = make_contact_sheets(te, test_vis, out_dir / "sheets", f"test_{cname}")

        n_both = sum(1 for x in te if x["tier"] == "BOTH")
        n_g = sum(1 for x in te if x["tier"] == "GDINO_ONLY")
        n_d = sum(1 for x in te if x["tier"] == "DFINE_ONLY")
        print(
            f"  {cname:8s} | Train2000 missing/wrong: {len(tr):3d} ({len(sheets_tr)} sheets) | "
            f"Test1000 cands: {len(te):3d} [BOTH={n_both}, GDINO_ONLY={n_g}, DFINE_ONLY={n_d}] ({len(sheets_te)} sheets)",
            flush=True,
        )

    (out_dir / "candidates.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved manifest & contact sheets to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
