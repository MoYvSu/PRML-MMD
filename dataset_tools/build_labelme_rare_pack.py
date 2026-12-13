"""Build a single flat LabelMe annotation folder containing all prioritized Train2000 & Test1000
ultra-rare samples (un-stitched original images + clean pre-filled LabelMe JSONs + labels.txt).
"""

import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import cv2

from multimodal_config import ROOT

LABELS = [
    "person",
    "boat",
    "animal",
    "seat",
    "sign",
    "bicycle",
    "car",
    "ball",
    "light",
    "garbage_can",
    "uav",
    "tricycle",
]

TRAIN_TARGETS = {
    # Wrong-GT / borderline tricycle check
    "000004_005_00000238.png": "train_wrong_gt_bicycle",
    "hehe_23_00000021.png": "train_check_tricycle",
    "shuming_377_00000053.png": "train_check_tricycle",
    # Missing ball GT
    **{
        fn: "train_missing_ball"
        for fn in [
            "001694.png", "001704.png", "001705.png", "001737.png", "001748.png",
            "001759.png", "001764.png", "001767.png", "000889.png", "000010_006_00000369.png",
        ]
    },
    # Wrong / missing boat GT
    **{
        fn: "train_missing_boat"
        for fn in [
            "003262.png", "003265.png", "000070.png", "000812.png", "000813.png", "000820.png",
            "000006_015_00000329.png", "000013_045_00000457.png", "000019_016_00000052.png",
            "000019_016_00000154.png", "shuming_706_00000375.png", "shuming_726_00000312.png",
            "shuming_729_00000290.png", "shuming_731_00000492.png", "shuming_736_00000331.png",
            "shuming_823_00000017.png",
        ]
    },
}

TEST_GROUPS = {
    "tricycle": [
        "000002_085_00000001.png", "001057.png", "001060.png", "001147.png",
        "000011_037_00000076.png", "000011_002_00000169.png", "000011_002_00000253.png",
        "000011_002_00000337.png", "000003_013_00000253.png",
    ],
    "uav_png": [
        "000198.png", "000221.png", "000222.png", "000225.png", "000240.png", "000241.png", "000244.png",
        "shuming_795_00000006.png", "shuming_847_00000075.png", "shuming_856_00000062.png",
        "shuming_796_00000066.png", "shuming_799_00000223.png", "shuming_800_00000216.png",
    ],
    "ball": [
        "000102.png", "001454.png", "001706.png", "001717.png", "001744.png", "001756.png", "002017.png",
        "000017_018_00000047.png", "shuming_1281_00000099.png", "shuming_1283_00000196.png",
        "shuming_1304_00000027.png", "shuming_1309_00000294.png", "shuming_1316_00000137.png",
        "shuming_1319_00000289.png", "shuming_1321_00000177.png", "shuming_1324_00000234.png",
        "shuming_1325_00000257.png", "shuming_1328_00000173.png", "shuming_1329_00000025.png",
        "shuming_1330_00000094.png", "shuming_1331_00000064.png",
    ],
    "boat": [
        "000712.png", "000717.png", "000725.png", "000728.png", "000730.png", "000941.png", "000948.png",
        "000988.png", "001293.png", "001298.png", "001937.png", "000006_010_00000098.png",
        "shuming_705_00000162.png", "shuming_741_00000249.png", "shuming_822_00000242.png",
    ],
}

BOLLARD_FP_IMGS = {"001057.png", "001060.png", "001147.png"}


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def make_shape(label: str, xyxy: list[float], desc: str = "") -> dict:
    return {
        "label": label,
        "points": [
            [round(float(xyxy[0]), 1), round(float(xyxy[1]), 1)],
            [round(float(xyxy[2]), 1), round(float(xyxy[3]), 1)],
        ],
        "group_id": None,
        "description": desc,
        "shape_type": "rectangle",
        "flags": {},
        "mask": None,
    }


def write_labelme(dst_img: Path, shapes: list[dict], h: int, w: int) -> None:
    payload = {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": dst_img.name,
        "imageData": None,
        "imageHeight": int(h),
        "imageWidth": int(w),
    }
    dst_img.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    train_vis = ROOT / "data/Train2000/visible"
    train_lbl = ROOT / "data/Train2000/labels"
    test_vis = ROOT / "data/Test1000/visible"
    out_dir = ROOT / "data/labelme_rare_pack"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    (out_dir / "labels.txt").write_text("\n".join(LABELS) + "\n", encoding="utf-8")

    test_targets: dict[str, list[str]] = {}
    for gname, fns in TEST_GROUPS.items():
        for fn in fns:
            test_targets.setdefault(fn, []).append(gname)

    overlap = set(TRAIN_TARGETS) & set(test_targets)
    assert not overlap, f"Filename collision between Train2000 & Test1000: {overlap}"

    cand = json.loads((ROOT / "data/rare_review/candidates.json").read_text(encoding="utf-8"))
    by_id = {
        it["id"]: it
        for sec in ("train_missing", "test_rare")
        for items in cand[sec].values()
        for it in items
    }
    short_ids = [
        tok
        for ln in (ROOT / "data/rare_review/shortlist_prescreened.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
        for tok in ln.split()
    ]
    train_sugg: dict[str, list[dict]] = {}
    test_tight_ball: dict[str, list[dict]] = {}
    for sid in short_ids:
        it = by_id[sid]
        if it["split"] == "Train2000":
            train_sugg.setdefault(it["image"], []).append(it)
        elif it["class_id"] == 7 and it.get("gdino_score", 0.0) > 0.0:
            test_tight_ball.setdefault(it["image"], []).append(it)

    manifest = []

    # 1. Train2000 samples (original GT + verified suggested missing/wrong boxes)
    for fn, reason in sorted(TRAIN_TARGETS.items()):
        src = train_vis / fn
        assert src.exists(), f"Missing Train2000 image: {src}"
        dst = out_dir / fn
        shutil.copy2(src, dst)
        img = cv2.imread(str(src))
        h, w = img.shape[:2]

        shapes = []
        existing = []
        lp = train_lbl / f"{src.stem}.txt"
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8-sig").splitlines():
                ps = ln.strip().split()
                if len(ps) < 5:
                    continue
                c = int(ps[0])
                cx, cy, bw, bh = map(float, ps[1:5])
                xyxy = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                existing.append((c, xyxy))
                shapes.append(make_shape(LABELS[c], xyxy, "orig_gt"))

        for it in train_sugg.get(fn, []):
            if it.get("tier") == "WRONG_GT?":
                ov_c = it.get("overlap_gt_cls")
                shapes.append(make_shape(LABELS[it["class_id"]], it["xyxy"], f"suggested_fix_from_gt{ov_c}"))
            else:
                if all(not (c == it["class_id"] and iou_xyxy(b, it["xyxy"]) > 0.35) for c, b in existing):
                    shapes.append(make_shape(LABELS[it["class_id"]], it["xyxy"], "suggested_missing"))

        write_labelme(dst, shapes, h, w)
        manifest.append({"file": fn, "split": "Train2000", "focus": [reason], "n_prefill": len(shapes)})

    # 2. Test1000 samples (clean 0.574 pre-annotations + tight GDINO ball boxes + bollards dropped)
    with ZipFile(ROOT / "results/1209_planA/results.zip") as zf:
        for fn, focus_list in sorted(test_targets.items()):
            src = test_vis / fn
            assert src.exists(), f"Missing Test1000 image: {src}"
            dst = out_dir / fn
            shutil.copy2(src, dst)
            img = cv2.imread(str(src))
            h, w = img.shape[:2]

            raw = []
            txt = zf.read(f"{src.stem}.txt").decode("utf-8", errors="ignore").strip()
            for ln in txt.splitlines():
                ps = ln.split()
                if len(ps) < 6:
                    continue
                c = int(ps[0])
                cx, cy, bw, bh, sc = map(float, ps[1:6])
                if sc < 0.30:
                    continue
                if fn in BOLLARD_FP_IMGS and c == 7:
                    continue
                xyxy = [
                    max(0.0, (cx - bw / 2) * w),
                    max(0.0, (cy - bh / 2) * h),
                    min(float(w), (cx + bw / 2) * w),
                    min(float(h), (cy + bh / 2) * h),
                ]
                raw.append((sc, c, xyxy))

            raw.sort(key=lambda x: -x[0])
            kept = []
            for sc, c, b in raw:
                if all(not (kc == c and iou_xyxy(b, kb) >= 0.65) for _, kc, kb in kept):
                    kept.append((sc, c, b))

            shapes = []
            used_tight = set()
            tballs = test_tight_ball.get(fn, [])
            for sc, c, b in kept:
                if c == 7 and tballs:
                    best_j = max(range(len(tballs)), key=lambda j: iou_xyxy(b, tballs[j]["xyxy"]))
                    if iou_xyxy(b, tballs[best_j]["xyxy"]) >= 0.15:
                        used_tight.add(best_j)
                        shapes.append(make_shape(LABELS[7], tballs[best_j]["xyxy"], f"pred_tight_ball_{sc:.2f}"))
                        continue
                shapes.append(make_shape(LABELS[c], b, f"pred_{sc:.2f}"))

            for j, tb in enumerate(tballs):
                if j not in used_tight:
                    gsc = tb["gdino_score"]
                    shapes.append(make_shape(LABELS[7], tb["xyxy"], f"gdino_ball_{gsc:.2f}"))

            write_labelme(dst, shapes, h, w)
            manifest.append({"file": fn, "split": "Test1000", "focus": focus_list, "n_prefill": len(shapes)})

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    n_tr = sum(1 for m in manifest if m["split"] == "Train2000")
    n_te = sum(1 for m in manifest if m["split"] == "Test1000")
    print(f"Built LabelMe pack at {out_dir}: {len(manifest)} images (Train2000={n_tr}, Test1000={n_te})")


if __name__ == "__main__":
    main()
