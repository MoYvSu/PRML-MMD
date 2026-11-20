"""Train the pretrained three-modal YOLO11n baseline on the grouped PRML split."""

import argparse
from pathlib import Path
import re

from multimodal_config import DEVICE, MODEL_CONFIG, ROOT
from prml.data_split import SEED, prepare_split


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
