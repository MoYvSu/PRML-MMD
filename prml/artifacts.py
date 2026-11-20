"""Keep the weights and validation previews needed to compare training runs."""

import csv
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.patches import imwrite
from ultralytics.utils.plotting import Annotator, colors, plot_results
import yaml


class TrainingArtifacts:
    def __init__(self, run: Path, data: Path, seed: int, interval: int, samples: int, confidence: float):
        self.interval = interval
        self.confidence = confidence
        self.monitor = run / "monitor"
        self.sample_list = None
        if samples:
            val_list = Path(yaml.safe_load(data.read_text(encoding="utf-8"))["val"])
            paths = val_list.read_text(encoding="utf-8").splitlines()
            selected = sorted(random.Random(seed).sample(paths, min(samples, len(paths))))
            self.monitor.mkdir()
            self.sample_list = self.monitor / "samples.txt"
            self.sample_list.write_text("\n".join(selected) + "\n", encoding="utf-8")

    def on_model_save(self, trainer):
        epoch = trainer.epoch + 1
        if epoch != 1 and epoch % self.interval and not trainer.stop:
            return

        checkpoint = trainer.wdir / f"epoch_{epoch:03d}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        shutil.copyfile(trainer.last, temporary)
        temporary.replace(checkpoint)
        LOGGER.info(f"Saved training checkpoint: {checkpoint}")

        if self.sample_list is not None:
            try:
                self.save_previews(trainer, epoch, checkpoint)
            except Exception:
                LOGGER.exception(f"Validation preview generation failed for epoch {epoch}")

    def save_previews(self, trainer, epoch: int, checkpoint: Path):
        """Render the same held-out validation samples with the just-saved weights."""
        destination = self.monitor / f"epoch_{epoch:03d}"
        if destination.exists():
            return
        with TemporaryDirectory(prefix=".preview-", dir=self.monitor) as directory:
            stage = Path(directory)
            detector = YOLO(str(checkpoint))
            predictions = detector.predict(
                source=str(self.sample_list),
                imgsz=trainer.args.imgsz,
                device=trainer.device,
                conf=self.confidence,
                max_det=trainer.args.max_det,
                stream=True,
                verbose=False,
            )
            rendered = 0
            for result in predictions:
                source = Path(result.path)
                labels = source.parent.parent / "labels" / f"{source.stem}.txt"
                path = stage / f"{source.stem}.jpg"
                if not imwrite(str(path), comparison_image(result, labels, self.confidence)):
                    raise OSError(f"Could not write preview: {path}")
                rendered += 1
            expected = len(self.sample_list.read_text(encoding="utf-8").splitlines())
            if rendered != expected:
                raise RuntimeError(f"Expected {expected} validation previews, wrote {rendered}.")
            stage.rename(destination)
        LOGGER.info(f"Saved {rendered} validation previews: {destination}")

    def on_train_end(self, trainer):
        rows = trainer.validator.metrics.summary()
        if rows:
            with (trainer.save_dir / "class_metrics.csv").open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        plot_results(file=trainer.csv)


def comparison_image(result, labels: Path, confidence: float) -> np.ndarray:
    """Draw ground truth and predictions on the RGB view of a seven-channel input."""
    visible = np.ascontiguousarray(result.orig_img[..., :3])
    height, width = visible.shape[:2]
    truth = Annotator(visible.copy(), pil=False)
    for line in labels.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        category, cx, cy, bw, bh = line.split()
        category = int(category)
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        box = [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height]
        truth.box_label(box, result.names[category], color=colors(category, bgr=True))

    predicted = result.plot(img=visible, color_mode="class")
    panels = []
    for image, title in ((truth.result(), "Ground truth"), (predicted, f"Predictions  conf >= {confidence:g}")):
        if width > 960:
            image = cv2.resize(image, (960, round(height * 960 / width)), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 32, 42))
        cv2.putText(panel, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.concatenate(panels, axis=1)
