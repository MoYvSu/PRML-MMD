"""Warm up newly initialized parameters before fine-tuning the pretrained model."""

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import intersect_dicts, unwrap_model


class PretrainedFreezeSchedule:
    def __init__(self, detector, epochs):
        checkpoint_model = detector.ckpt.get("ema") or detector.ckpt["model"]
        loaded = intersect_dicts(checkpoint_model.state_dict(), detector.model.state_dict())
        self.loaded_names = set(loaded)
        self.epochs = epochs

    def on_train_start(self, trainer):
        """Collect parameters after the trainer has built its optimizer and applied permanent freezes."""
        model = unwrap_model(trainer.model)
        self.pretrained = {
            name: parameter
            for name, parameter in model.named_parameters()
            if name in self.loaded_names and parameter.requires_grad
        }
        new_parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if name not in self.loaded_names and parameter.requires_grad
        }
        if not self.pretrained or not new_parameters:
            raise RuntimeError("Staged fine-tuning requires both loaded and newly initialized trainable parameters.")

        optimizer_parameters = {id(parameter) for group in trainer.optimizer.param_groups for parameter in group["params"]}
        if any(id(parameter) not in optimizer_parameters for parameter in self.pretrained.values()):
            raise RuntimeError("The optimizer must include pretrained parameters before the temporary freeze.")

        self.permanent_freezes = list(trainer.freeze_layer_names)
        self.pretrained_norms = [
            name for name, module in model.named_modules()
            if isinstance(module, torch.nn.BatchNorm2d) and f"{name}.running_mean" in self.loaded_names
        ]
        self.active = None
        LOGGER.info(
            f"Staged fine-tuning: {len(self.pretrained)} pretrained parameter tensors, "
            f"{len(new_parameters)} newly initialized parameter tensors."
        )

    def on_train_epoch_start(self, trainer):
        frozen = trainer.epoch < self.epochs
        if frozen == self.active:
            return
        for parameter in self.pretrained.values():
            parameter.requires_grad_(not frozen)
        trainer.freeze_layer_names = self.permanent_freezes + (self.pretrained_norms if frozen else [])
        self.active = frozen
        phase = "training newly initialized parameters" if frozen else "joint fine-tuning"
        LOGGER.info(f"Epoch {trainer.epoch + 1}: {phase}.")
