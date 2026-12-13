"""Generate a leak-free, subdomain- and rare-class-stratified K-fold split for PRML-MMD."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from multimodal_config import ROOT

DEFAULT_SEED = 20261210
DEFAULT_FOLDS = 5
SEQUENCE_NAME = re.compile(r"(.+)_([0-9]{2,})")


def image_subdomain(path: Path) -> str:
    if path.suffix.lower() == ".jpg":
        return "jpg"
    if path.stem.isdigit() and len(path.stem) == 6:
        return "png_6dig"
    return "png_clip"


def build_stratified_group_kfold(
    dataset_dir: Path | None = None,
    n_folds: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
    out_dir: Path | None = None,
) -> Path:
    dataset = dataset_dir or (ROOT / "data/Train2000")
    images = sorted(
        p for p in (dataset / "visible").iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg"}
    )
    if len(images) < n_folds:
        raise ValueError(f"Expected >= {n_folds} images in {dataset / 'visible'}, got {len(images)}")

    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    img_tags: dict[Path, Counter] = {}
    for img in images:
        lbl = dataset / "labels" / f"{img.stem}.txt"
        sub = image_subdomain(img)
        tags = Counter()
        tags[f"sub:{sub}"] += 1
        tags["img"] += 1
        seen_cls = set()
        for line in lbl.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            c = int(line.split()[0])
            seen_cls.add(c)
        for c in seen_cls:
            tags[f"cls:{c}"] += 1
            if c == 10 and sub != "jpg":
                tags["cls:uav_png"] += 1
        img_tags[img] = tags
        m = SEQUENCE_NAME.fullmatch(img.stem)
        key = ("seq", m[1]) if m else ("img", img.stem)
        groups[key].append(img)

    group_tags: dict[tuple[str, str], Counter] = {}
    total_tags = Counter()
    for g, members in groups.items():
        gt = Counter()
        for img in members:
            gt.update(img_tags[img])
        group_tags[g] = gt
        total_tags.update(gt)

    target = {tag: cnt / float(n_folds) for tag, cnt in total_tags.items()}
    # Prioritize rare tags heavily, plus image/subdomain balance.
    tag_weight = {}
    for tag, cnt in total_tags.items():
        if tag == "img":
            tag_weight[tag] = 4.0
        elif tag.startswith("sub:"):
            tag_weight[tag] = 3.0
        elif tag in {"cls:11", "cls:uav_png"}:
            tag_weight[tag] = 8.0
        elif tag in {"cls:7", "cls:1", "cls:9"}:
            tag_weight[tag] = 4.0
        else:
            tag_weight[tag] = 1.0

    # Assign rarest-class groups first so ultra-rare groups distribute evenly.
    def _group_rarity(g: tuple[str, str]) -> tuple[int, int, str]:
        gt = group_tags[g]
        rarest = min(total_tags[t] for t in gt if t != "img")
        return (rarest, -len(groups[g]), f"{g[0]}:{g[1]}")

    rng = random.Random(seed)
    # Break ties deterministically with seeded jitter across restarts, picking best global score.
    base_keys = sorted(groups.keys(), key=_group_rarity)
    best_folds = None
    best_obj = float("inf")

    for trial in range(32):
        # Keep strict rarity buckets, shuffle only within equal-rarity buckets.
        buckets: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for g in base_keys:
            rarest = min(total_tags[t] for t in group_tags[g] if t != "img")
            buckets[rarest].append(g)
        ordered = []
        for r in sorted(buckets.keys()):
            b = list(buckets[r])
            if trial > 0:
                rng.shuffle(b)
            ordered.extend(b)

        fold_imgs: list[list[Path]] = [[] for _ in range(n_folds)]
        fold_counts: list[Counter] = [Counter() for _ in range(n_folds)]

        for g in ordered:
            gt = group_tags[g]
            best_f = 0
            best_delta = float("inf")
            for f in range(n_folds):
                delta = 0.0
                fc = fold_counts[f]
                for t, v in gt.items():
                    tgt = max(1.0, target[t])
                    old_err = (fc[t] - target[t]) ** 2 / tgt
                    new_err = (fc[t] + v - target[t]) ** 2 / tgt
                    delta += tag_weight[t] * (new_err - old_err)
                # Slight tie-breaker favoring smaller fold
                delta += 1e-4 * fc["img"]
                if delta < best_delta:
                    best_delta = delta
                    best_f = f
            fold_imgs[best_f].extend(groups[g])
            fold_counts[best_f].update(gt)

        obj = 0.0
        for f in range(n_folds):
            fc = fold_counts[f]
            for t, tgt_val in target.items():
                obj += tag_weight[t] * ((fc[t] - tgt_val) ** 2 / max(1.0, tgt_val))
        if obj < best_obj:
            best_obj = obj
            best_folds = (fold_imgs, fold_counts)

    assert best_folds is not None
    fold_imgs, fold_counts = best_folds

    split_root = out_dir or (ROOT / f"data/splits/kfold{n_folds}_stratified_s{seed}")
    split_root.mkdir(parents=True, exist_ok=True)

    all_set = set(images)
    summary = {"seed": seed, "n_folds": n_folds, "total_images": len(images), "objective": round(best_obj, 4), "folds": []}
    for f in range(n_folds):
        val_list = sorted(fold_imgs[f])
        train_list = sorted(all_set - set(val_list))
        fdir = split_root / f"fold_{f}"
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "train.txt").write_text("".join(f"{p.as_posix()}\n" for p in train_list), encoding="utf-8")
        (fdir / "val.txt").write_text("".join(f"{p.as_posix()}\n" for p in val_list), encoding="utf-8")
        fc = fold_counts[f]
        summary["folds"].append({
            "fold": f,
            "train_images": len(train_list),
            "val_images": len(val_list),
            "subdomains": {k.split(":")[1]: fc[k] for k in ("sub:jpg", "sub:png_6dig", "sub:png_clip")},
            "classes_img_count": {k.split(":")[1]: fc[k] for k in sorted(fc) if k.startswith("cls:")},
        })

    (split_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Created {n_folds}-fold stratified grouped split at {split_root} (obj={best_obj:.4f})")
    for row in summary["folds"]:
        c = row["classes_img_count"]
        print(
            f"  fold_{row['fold']}: val={row['val_images']} sub={row['subdomains']} | "
            f"tri={c.get('11',0)} uav_png={c.get('uav_png',0)} ball={c.get('7',0)} boat={c.get('1',0)} gcan={c.get('9',0)}"
        )
    return split_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    build_stratified_group_kfold(n_folds=args.folds, seed=args.seed)


if __name__ == "__main__":
    main()
