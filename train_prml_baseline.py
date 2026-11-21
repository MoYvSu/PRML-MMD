"""Train a pretrained three-modal YOLO11 model on the grouped PRML split."""

import argparse
from hashlib import sha256
import logging
from pathlib import Path
import re

import yaml

from multimodal_config import DEVICE, MODEL_CONFIG, ROOT
from prml.data_split import SEED, prepare_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/train/baseline.yaml", help="Training recipe YAML.")
    parser.add_argument("--epochs", type=int, help="Override the number of epochs in the recipe.")
    parser.add_argument("--name", help="Run directory name under runs/.")
    parser.add_argument("--weights", type=Path, help="Override the local COCO-pretrained YOLO11 weights.")
    parser.add_argument("--split-only", action="store_true", help="Prepare or verify the fixed split and exit.")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scale = config.get("model_scale", "n")
    if scale not in ("n", "s", "m", "l", "x"):
        parser.error("model_scale must be one of n, s, m, l, x")
    crop_probability = config.get("small_target_crop", 0.0)
    if type(crop_probability) not in (int, float) or not 0 <= crop_probability <= 1:
        parser.error("small_target_crop must be a probability between 0 and 1")
    training = config["training"]
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if training["epochs"] < 1:
        parser.error("epochs must be at least 1")
    freeze_epochs = config.get("freeze_pretrained_epochs", 0)
    if type(freeze_epochs) is not int or not 0 <= freeze_epochs < training["epochs"]:
        parser.error("freeze_pretrained_epochs must be a nonnegative integer smaller than epochs")
    depth_encoding = config.get("depth_encoding")
    if depth_encoding is not None:
        from ultralytics.data.multimodal import METRIC_DEPTH_ENCODING

        if depth_encoding != METRIC_DEPTH_ENCODING:
            parser.error(f"depth_encoding must be {METRIC_DEPTH_ENCODING} or omitted")
    rare_classes = config.get("rare_repeat_classes", [])
    if (
        not isinstance(rare_classes, list)
        or any(type(category) is not int or category < 0 for category in rare_classes)
        or len(set(rare_classes)) != len(rare_classes)
    ):
        parser.error("rare_repeat_classes must be a list of distinct nonnegative class IDs")
    prefix = "baseline" if scale == "n" else f"yolo11{scale}"
    if crop_probability:
        prefix += "_small_crop"
    if freeze_epochs:
        prefix += f"_freeze{freeze_epochs}"
    if depth_encoding:
        prefix += f"_{depth_encoding}"
    if rare_classes:
        prefix += "_rare_repeat"
    name = args.name or f"{prefix}_pretrained_{training['imgsz']}_e{training['epochs']}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        parser.error("--name must be a single run directory name")

    data = prepare_split()
    if args.split_only:
        return

    weights = (args.weights or ROOT / config["pretrained_weights"]).resolve()
    if not weights.is_file():
        parser.error(f"Pretrained weights are missing: {weights}")
    artifacts = config["artifacts"]
    if artifacts["interval"] < 1 or artifacts["samples"] < 0 or not 0 <= artifacts["confidence"] <= 1:
        parser.error("artifacts require interval >= 1, samples >= 0 and confidence in [0, 1]")

    run = ROOT / "runs" / name
    run.mkdir(parents=True, exist_ok=False)
    train_baseline(
        run,
        data,
        weights,
        training,
        artifacts,
        config_path,
        scale,
        crop_probability=crop_probability,
        freeze_epochs=freeze_epochs,
        depth_encoding=depth_encoding,
        rare_classes=rare_classes,
    )


def train_baseline(
    run,
    data,
    weights,
    training,
    artifacts,
    config_path,
    scale,
    *,
    crop_probability=0.0,
    freeze_epochs=0,
    depth_encoding=None,
    rare_classes=(),
):
    import torch
    from ultralytics import YOLO, __version__
    from ultralytics.utils import GIT, LOGGER

    from prml.artifacts import TrainingArtifacts

    sources = [weights, MODEL_CONFIG, data, data.parent / "train.txt", data.parent / "val.txt"]
    if crop_probability or depth_encoding is not None or rare_classes:
        dataset_config = yaml.safe_load(data.read_text(encoding="utf-8"))
        if crop_probability:
            dataset_config["small_target_crop"] = crop_probability
        if depth_encoding is not None:
            dataset_config["depth_encoding"] = depth_encoding
        if rare_classes:
            dataset_config["rare_repeat_classes"] = list(rare_classes)
        data = run / "dataset.yaml"
        data.write_text(yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8")
        sources.append(data)

    effective = {
        "config": str(config_path),
        "git_commit": GIT.commit,
        "ultralytics_version": __version__,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "model": str(MODEL_CONFIG),
        "model_scale": scale,
        "data": str(data),
        "small_target_crop": crop_probability,
        "freeze_pretrained_epochs": freeze_epochs,
        "depth_encoding": depth_encoding,
        "rare_repeat_classes": list(rare_classes),
        "weights": str(weights),
        "training": {**training, "device": DEVICE, "seed": SEED},
        "artifacts": artifacts,
    }
    effective["sha256"] = {str(source): sha256(source.read_bytes()).hexdigest() for source in sources}
    (run / "resolved.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")

    log = logging.FileHandler(run / "train.log", encoding="utf-8")
    LOGGER.addHandler(log)
    try:
        torch.set_num_threads(4)
        # Ultralytics takes the scale from the filename and loads the shared YAML.
        scaled_config = MODEL_CONFIG.with_stem(f"{MODEL_CONFIG.stem}{scale}")
        model = YOLO(str(scaled_config))
        model.load(str(weights))
        if freeze_epochs:
            from prml.freeze_schedule import PretrainedFreezeSchedule

            schedule = PretrainedFreezeSchedule(model, freeze_epochs)
            model.add_callback("on_train_start", schedule.on_train_start)
            model.add_callback("on_train_epoch_start", schedule.on_train_epoch_start)
        recorder = TrainingArtifacts(run, data, SEED, **artifacts)
        model.add_callback("on_model_save", recorder.on_model_save)
        model.add_callback("on_train_end", recorder.on_train_end)
        trainer_class = None
        if rare_classes:
            from prml.rare_sampling import RareRepeatTrainer

            trainer_class = RareRepeatTrainer
        model.train(
            trainer=trainer_class,
            data=str(data),
            device=DEVICE,
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
            plots=False,
            seed=SEED,
            verbose=True,
            **training,
        )
    finally:
        LOGGER.removeHandler(log)
        log.close()


if __name__ == "__main__":
    main()
