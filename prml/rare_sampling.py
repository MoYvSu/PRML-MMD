"""Repeat rare-class images within a fixed training budget."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from torch.utils.data import Sampler
from ultralytics.data import build_dataloader
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import LOGGER

from prml.data_split import SEQUENCE_NAME


class RareRepeatSampler(Sampler[int]):
    """Replace common-only image draws with one repeat per rare capture sequence."""

    def __init__(self, labels, class_ids, seed):
        self.seed = seed
        self.files = [Path(label["im_file"]) for label in labels]
        self.classes = [set(map(int, label["cls"].reshape(-1))) for label in labels]
        self.targets = set(class_ids)
        frequency = Counter(category for categories in self.classes for category in categories)
        if not self.targets <= frequency.keys():
            raise ValueError("Every rare_repeat_classes entry must occur in the training split.")
        common = {category for category, count in frequency.items() if count * 10 >= len(self.files)} - self.targets
        self.donors = []
        groups = defaultdict(list)
        for index, (path, categories) in enumerate(zip(self.files, self.classes)):
            if categories & self.targets:
                suffix = SEQUENCE_NAME.fullmatch(path.stem)
                key = ("sequence", suffix[1]) if suffix else ("image", path.stem)
                groups[path.parent, key].append(index)
            elif categories and categories <= common:
                self.donors.append(index)
        if not self.donors:
            raise ValueError("Rare-class repeats require images containing only common classes.")

        self.groups = list(groups.values())
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = random.Random(self.seed + epoch)
        groups = rng.sample(self.groups, min(len(self.groups), len(self.donors)))
        self.repeated = [rng.choice(group) for group in groups]
        self.replaced = set(rng.sample(self.donors, len(self.repeated)))
        self.plan = [index for index in range(len(self.files)) if index not in self.replaced] + self.repeated
        rng.shuffle(self.plan)

    def __iter__(self):
        return iter(self.plan)

    def __len__(self):
        return len(self.files)


class RareRepeatTrainer(DetectionTrainer):
    """Use the repeat sampler for training and the standard loader for validation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_epoch = None
        self.add_callback("on_train_epoch_start", self.record_sampling_epoch)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        if dataset.rect:
            raise ValueError("Rare-class repeats require rect=False.")
        sampler = RareRepeatSampler(dataset.labels, self.data["rare_repeat_classes"], self.args.seed)
        return build_dataloader(
            dataset, batch_size, self.args.workers, rank=rank, drop_last=self.args.compile, sampler=sampler
        )

    def record_sampling_epoch(self, trainer):
        sampler = trainer.train_loader.sampler
        sampler.set_epoch(trainer.epoch)
        if trainer.epoch == self.logged_epoch:
            return
        counts = Counter(category for index in sampler.plan for category in sampler.classes[index] & sampler.targets)
        record = {
            "epoch": trainer.epoch + 1,
            "draws": len(sampler),
            "rare_capture_groups": len(sampler.groups),
            "draws_by_rare_class": {trainer.data["names"][key]: counts[key] for key in sorted(sampler.targets)},
            "repeated_files": sorted(sampler.files[index].name for index in sampler.repeated),
            "replaced_files": sorted(sampler.files[index].name for index in sampler.replaced),
        }
        with (trainer.save_dir / "rare_sampling.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        self.logged_epoch = trainer.epoch
        LOGGER.info(
            f"Rare sampling epoch {record['epoch']}: {record['draws']} draws, "
            f"{len(sampler.repeated)} repeats, {record['draws_by_rare_class']}."
        )
