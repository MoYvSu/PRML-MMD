"""Train the pretrained three-modal YOLO11n baseline on the grouped PRML split."""

import argparse
from collections import Counter, defaultdict
import errno
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import yaml

from multimodal_config import DATA_CONFIG, DEVICE, MODEL_CONFIG, ROOT

SEED = 20261120
VAL_FRACTION = 0.2
SPLIT_DIR = ROOT / "data/splits/grouped_80_20_s20261120"
SEQUENCE_NAME = re.compile(r"(.+)_([0-9]{2,})")


def prepare_split() -> Path:
    """Reproduce the pilot's 80/20 split using labels and recognizable capture sequences."""
    dataset = ROOT / "data/Train2000"
    images = sorted(
        path for path in (dataset / "visible").iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg"}
    )
    if len(images) < 2:
        raise ValueError(f"Need at least two labeled images in {dataset / 'visible'}")

    groups = defaultdict(list)
    tags_by_image = {}
    for image in images:
        label = dataset / "labels" / f"{image.stem}.txt"
        classes = {int(line.split()[0]) for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
        tags_by_image[image] = (*sorted(classes), image.suffix.lower())
        match = SEQUENCE_NAME.fullmatch(image.stem)
        key = ("sequence", match[1]) if match else ("image", image.stem)
        groups[key].append(image)

    train_images, val_images = choose_split(images, groups, tags_by_image)
    data_yaml = materialize_split(train_images, val_images)
    print(f"Frozen split: {len(train_images)} training, {len(val_images)} validation ({data_yaml})")
    return data_yaml


def choose_split(images, groups, tags_by_image):
    """Choose a seeded group split with similar class and image-format frequencies."""
    total_counts = Counter(tag for tags in tags_by_image.values() for tag in tags)
    target_counts = {tag: count * VAL_FRACTION for tag, count in total_counts.items()}
    val_size = max(1, round(len(images) * VAL_FRACTION))
    rng = random.Random(SEED)
    group_order = sorted(groups)
    best_score = float("inf")
    best_val = None
    for _ in range(256):
        rng.shuffle(group_order)
        val = []
        for group in group_order:
            if len(val) + len(groups[group]) <= val_size:
                val.extend(groups[group])
            if len(val) == val_size:
                break
        if len(val) != val_size:
            continue

        val_counts = Counter(tag for image in val for tag in tags_by_image[image])
        if not all(0 < val_counts[tag] < count for tag, count in total_counts.items()):
            continue
        score = sum((val_counts[tag] - target) ** 2 / max(1, target) for tag, target in target_counts.items())
        if score < best_score:
            best_score, best_val = score, val

    if best_val is None:
        raise ValueError("Could not split the capture groups with class and format coverage in both sets.")
    return sorted(set(images) - set(best_val)), sorted(best_val)


def materialize_split(train_images, val_images) -> Path:
    """Publish split files together and validate any existing manifests before reuse."""
    train_list, val_list = SPLIT_DIR / "train.txt", SPLIT_DIR / "val.txt"
    data_yaml = SPLIT_DIR / "data.yaml"
    config = yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8"))
    config.update(path=str(ROOT), train=str(train_list), val=str(val_list), test=str(ROOT / "data/Test1000/visible"))
    files = {
        train_list.name: "".join(f"{image.as_posix()}\n" for image in train_images),
        val_list.name: "".join(f"{image.as_posix()}\n" for image in val_images),
        data_yaml.name: yaml.safe_dump(config),
    }
    if not SPLIT_DIR.exists():
        SPLIT_DIR.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-", dir=SPLIT_DIR.parent) as temporary:
            staging = Path(temporary)
            for name, content in files.items():
                (staging / name).write_text(content, encoding="utf-8")
            try:
                staging.rename(SPLIT_DIR)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise

    for name, content in files.items():
        path = SPLIT_DIR / name
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Generated split differs from the saved manifest: {path}")
    return data_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--name", help="Run directory name under runs/.")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11n.pt", help="Local COCO-pretrained YOLO11n weights.")
    parser.add_argument("--split-only", action="store_true", help="Prepare or verify the fixed split and exit.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    name = args.name or f"baseline_pretrained_1024_e{args.epochs}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        parser.error("--name must be a single run directory name")

    data = prepare_split()
    if args.split_only:
        return

    weights = args.weights.resolve()
    if not weights.is_file():
        parser.error(f"Pretrained weights are missing: {weights}")
    runs = ROOT / "runs"
    (runs / name).mkdir(parents=True, exist_ok=False)

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(str(MODEL_CONFIG))
    model.load(str(weights))
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=1024,
        batch=8,
        workers=4,
        device=DEVICE,
        project=str(runs),
        name=name,
        exist_ok=True,
        close_mosaic=10,
        cache=False,
        max_det=100,
        plots=False,
        amp=True,
        seed=SEED,
        verbose=True,
    )


if __name__ == "__main__":
    main()
