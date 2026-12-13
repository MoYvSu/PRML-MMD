"""Dual-Backbone RGB+IR RF-DETR-Large (2026, DINOv2-ViT-S) for PRML-MMD cross-architecture fusion.

Combines:
- Symmetric Dual DINOv2-ViT-S backbones (RGB + IR, ZERO Depth dead weight)
- Non-zero SpatialRGBIRFusion (starts 0.85*RGB + 0.15*IR, auto-fallback on black IR borders / modality drop)
- Anti-laziness mutually exclusive RGB/IR modality dropout (rgb_drop=0.22, ir_drop=0.15, annealed in final epochs)
- Official DINOv2 layer-wise LR decay on both RGB & IR encoders (1.5x higher LR on IR for thermal adaptation)
- Reuses proven 100% original Train2000/labels + CopyPasteBank + zoom_crop + rare_rfs + EMA + SWA + local_g3_42x45
"""

import argparse
from collections import Counter
import copy
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from multimodal_config import ROOT
from prml.multimodal_dfine import SpatialRGBIRFusion, read_three_modal_arrays
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    DEFAULT_TEST_DIR,
    PRMLThreeModalDataset,
    ThreeModalCopyPasteBank,
    _box_area,
    _cell_index,
    _overlap,
    _tile_rects,
    apply_export_postproc,
    average_state_dicts,
    collate_fn,
    compute_metrics,
    fuse_local_tiles,
    load_yolo_labels,
    pack_three_modal_tensor,
    resize_batch_multimodal,
)
from train_prml_mmgdino_3modal import image_subdomain
from train_prml_rfdetr import (
    COCO91_WARM_MAP,
    DEFAULT_WEIGHTS as DEFAULT_RFDETR_WEIGHTS,
    MULTI_SCALE_HW as RFDETR_MS_HW,
    _bootstrap_rfdetr,
    build_prml_rfdetr,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


class DualRGBIRRFDetrBackbone(nn.Module):
    """Dual DINOv2-ViT RGB+IR backbone wrapping RF-DETR's backbone[0] with SpatialRGBIRFusion."""

    def __init__(self, rgb_backbone: nn.Module):
        super().__init__()
        self.rgb_backbone = rgb_backbone
        self.ir_backbone = copy.deepcopy(rgb_backbone)
        out_ch = int(getattr(rgb_backbone, "out_channels", 256))
        n_levels = len(getattr(rgb_backbone, "projector_scale", ["P4"]))
        self.fusions = nn.ModuleList(
            [SpatialRGBIRFusion(out_ch, gate_dim=64, init_rgb_bias=1.73) for _ in range(n_levels)]
        )
        self.register_buffer("imnet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imnet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, tensor_list):
        _bootstrap_rfdetr()
        from rfdetr.utilities.tensors import NestedTensor

        x = tensor_list.tensors  # [B, 6 or 8, H, W] in [0, 1]
        rgb01, ir01 = x[:, 0:3], x[:, 3:6]
        rgb_valid = (rgb01.amax(dim=1, keepdim=True) > 0.005).to(rgb01.dtype)
        ir_valid = (ir01.amax(dim=1, keepdim=True) > 0.015).to(rgb01.dtype)

        mean = self.imnet_mean.to(device=x.device, dtype=x.dtype)
        std = self.imnet_std.to(device=x.device, dtype=x.dtype)
        rgb_n = ((rgb01 - mean) / std) * rgb_valid
        ir_n = ((ir01 - mean) / std) * ir_valid

        nt_rgb = NestedTensor(rgb_n, tensor_list.mask, tensor_list.no_padding)
        nt_ir = NestedTensor(ir_n, tensor_list.mask, tensor_list.no_padding)
        rgb_out, _ = self.rgb_backbone(nt_rgb)
        ir_out, _ = self.ir_backbone(nt_ir)

        fused_out = []
        for nt_r, nt_i, fuse in zip(rgb_out, ir_out, self.fusions):
            f = fuse(nt_r.tensors, nt_i.tensors, rgb_valid, ir_valid)
            fused_out.append(NestedTensor(f, nt_r.mask, nt_r.no_padding))
        return fused_out, None

    def injection_energies(self) -> list[float]:
        return [round(f.last_ir_weight, 4) for f in self.fusions]


def build_rgbir_rfdetr(
    weights_path: Path = DEFAULT_RFDETR_WEIGHTS,
    shape: tuple[int, int] = (704, 1280),
    grad_ckpt: bool = False,
    load_pretrained: bool = True,
    lr: float = 1.0e-4,
    lr_encoder: float = 1.5e-4,
    lr_vit_layer_decay: float = 0.8,
    lr_component_decay: float = 0.7,
    weight_decay: float = 1.0e-4,
):
    model, criterion, postprocess, rf_args = build_prml_rfdetr(
        weights_path=weights_path,
        shape=shape,
        grad_ckpt=grad_ckpt,
        load_pretrained=load_pretrained,
        warm_map=COCO91_WARM_MAP if load_pretrained else None,
        lr=lr,
        lr_encoder=lr_encoder,
        lr_vit_layer_decay=lr_vit_layer_decay,
        lr_component_decay=lr_component_decay,
        weight_decay=weight_decay,
        num_select=300,
    )
    model.backbone[0] = DualRGBIRRFDetrBackbone(model.backbone[0])
    return model, criterion, postprocess, rf_args


def build_dual_optimizer_groups(rf_args, model: nn.Module, ir_lr_mult: float = 1.5, lr_fusion: float = 3.0e-4) -> list[dict]:
    """Preserve official DINOv2 layer-wise LR decay on BOTH RGB and IR backbones + fusion gate LR."""
    dual_bb: DualRGBIRRFDetrBackbone = model.backbone[0]
    rgb_pairs = dual_bb.rgb_backbone.get_named_param_lr_pairs(rf_args, prefix="backbone.0.rgb_backbone")
    ir_pairs = dual_bb.ir_backbone.get_named_param_lr_pairs(rf_args, prefix="backbone.0.ir_backbone")
    for pdict in ir_pairs.values():
        pdict["lr"] = float(pdict["lr"]) * ir_lr_mult

    handled = set(rgb_pairs.keys()) | set(ir_pairs.keys())
    single_groups = [pdict for pdict in list(rgb_pairs.values()) + list(ir_pairs.values()) if pdict["params"].requires_grad]

    for name, param in model.named_parameters():
        if not param.requires_grad or name in handled:
            continue
        if "backbone.0.fusions" in name:
            lr_val = lr_fusion
        elif "backbone.0.ir_backbone" in name:
            lr_val = rf_args.lr * ir_lr_mult
        elif "transformer.decoder" in name:
            lr_val = rf_args.lr * rf_args.lr_component_decay
        else:
            lr_val = rf_args.lr
        wd_val = 0.0 if (param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()) else rf_args.weight_decay
        single_groups.append({"params": param, "lr": lr_val, "weight_decay": wd_val})

    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for g in single_groups:
        key = (round(float(g["lr"]), 10), round(float(g.get("weight_decay", rf_args.weight_decay)), 10))
        buckets.setdefault(key, []).append(g["params"])

    merged = [{"params": params, "lr": lr_val, "weight_decay": wd_val} for (lr_val, wd_val), params in buckets.items()]
    lrs = sorted({round(g["lr"], 8) for g in merged})
    print(f"Dual RF-DETR optimizer groups: {len(merged)} buckets | LR range: [{lrs[0]:.2e} .. {lrs[-1]:.2e}]", flush=True)
    return merged


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.993, tau: float = 100.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def predict_batch_rfdetr(
    model: nn.Module,
    postprocess,
    tensors: list[torch.Tensor],
    orig_shapes: list[tuple[int, int]],
    max_det: int = 100,
    conf_thr: float = 0.001,
) -> list[np.ndarray]:
    _bootstrap_rfdetr()
    from rfdetr.utilities.tensors import NestedTensor

    batch = torch.stack(tensors, dim=0).cuda(non_blocking=True)
    mask = torch.zeros((batch.shape[0], batch.shape[2], batch.shape[3]), dtype=torch.bool, device=batch.device)
    nt = NestedTensor(batch, mask)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(nt)
    outputs = {k: (v.float() if torch.is_tensor(v) else v) for k, v in outputs.items()}
    target_sizes = torch.tensor(orig_shapes, dtype=torch.long, device=batch.device)
    results = postprocess(outputs, target_sizes)

    preds = []
    for res, (h, w) in zip(results, orig_shapes):
        scores = res["scores"].cpu().numpy()
        labels = res["labels"].cpu().numpy()
        boxes = res["boxes"].cpu().numpy()
        keep = (scores >= conf_thr) & (labels >= 0) & (labels < len(CLASS_NAMES))
        scores, labels, boxes = scores[keep], labels[keep], boxes[keep]
        if len(scores) == 0:
            preds.append(np.zeros((0, 6), dtype=np.float32))
            continue
        order = np.argsort(-scores, kind="stable")[:max_det]
        scores, labels, boxes = scores[order], labels[order], boxes[order]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h))
        valid = (boxes[:, 2] - boxes[:, 0] > 0.5) & (boxes[:, 3] - boxes[:, 1] > 0.5)
        preds.append(np.column_stack([boxes[valid], scores[valid], labels[valid]]).astype(np.float32))
    return preds


@torch.no_grad()
def evaluate_rfdetr(model, postprocess, loader, max_det: int = 100) -> dict:
    model.eval()
    records = []
    for imgs, targets in loader:
        shapes = [t["orig_size"] for t in targets]
        preds = predict_batch_rfdetr(model, postprocess, [imgs[i] for i in range(len(imgs))], shapes, max_det=max_det)
        for pred, t in zip(preds, targets):
            p = Path(t["path"])
            records.append(
                {
                    "gt": t["gt_xyxy_px"],
                    "gt_cls": t["class_labels"].numpy(),
                    "tiny": t["gt_tiny"],
                    "pred": pred,
                    "sub": image_subdomain(p),
                    "ext": p.suffix.lower(),
                }
            )
    return {
        "all": compute_metrics(records),
        "png_1080p": compute_metrics([r for r in records if r["ext"] == ".png"]),
        "jpg_360p": compute_metrics([r for r in records if r["ext"] == ".jpg"]),
        "png_6dig": compute_metrics([r for r in records if r["sub"] == "png_6dig"]),
        "png_clip": compute_metrics([r for r in records if r["sub"] == "png_clip"]),
    }


def _read_list(path: Path) -> list[Path]:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            p = Path(ln)
            out.append(p if p.is_absolute() else (ROOT / p).resolve())
    return out


def build_train_items(args) -> list[tuple[Path, Path | None]]:
    if args.full_data:
        vis_dir = ROOT / "data/Train2000/visible"
        base = sorted(p for p in vis_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        assert len(base) == 2000
    else:
        base = _read_list(args.train_list)

    items: list[tuple[Path, Path | None]] = []
    rfs_counts = Counter()
    for p in base:
        items.append((p, None))
        is_jpg = p.suffix.lower() == ".jpg"
        if is_jpg and args.jpg_weight > 1.0:
            for _ in range(int(round(args.jpg_weight)) - 1):
                items.append((p, None))
        elif (not is_jpg) and args.rare_rfs:
            cls, _ = load_yolo_labels(p, label_dir=None)
            if len(cls):
                if 11 in cls or 10 in cls:
                    for _ in range(3):
                        items.append((p, None))
                    rfs_counts[3] += 1
                elif 7 in cls:
                    items.append((p, None))
                    rfs_counts[1] += 1
    if args.rare_rfs:
        print(f"Rare RFS extras applied: {dict(rfs_counts)}", flush=True)
    return items


def train(args) -> None:
    _bootstrap_rfdetr()
    from rfdetr.utilities.tensors import NestedTensor

    seed_everything(args.seed)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = ROOT / "runs" / args.name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    model, criterion, postprocess, rf_args = build_rgbir_rfdetr(
        weights_path=args.weights,
        shape=(args.img_h, args.img_w),
        grad_ckpt=args.grad_ckpt,
        load_pretrained=True,
        lr=args.lr,
        lr_encoder=args.lr_encoder,
        lr_vit_layer_decay=args.lr_vit_layer_decay,
        lr_component_decay=args.lr_component_decay,
        weight_decay=args.weight_decay,
    )
    model.cuda()
    criterion.cuda()

    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    ir_m = sum(p.numel() for n, p in model.named_parameters() if "ir_backbone" in n) / 1e6
    fuse_m = sum(p.numel() for n, p in model.named_parameters() if "backbone.0.fusions" in n) / 1e6
    print(f"Dual RGB+IR RF-DETR-Large (DINOv2-ViT-S): total={total_m:.2f}M, ir={ir_m:.2f}M, fusion={fuse_m:.2f}M", flush=True)

    train_items = build_train_items(args)
    val_items = [] if args.full_data else [(p, None) for p in _read_list(args.val_list)]
    print(f"Training samples: {len(train_items)} (full_data={args.full_data}) | val={len(val_items)}", flush=True)

    resolved = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "arch": "rfdetr_rgbir_dual",
        "train_samples": len(train_items),
        "total_params_m": round(total_m, 2),
    }
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    load_h = max(args.img_h, max(hw[0] for hw in RFDETR_MS_HW)) if args.multi_scale else args.img_h
    load_w = max(args.img_w, max(hw[1] for hw in RFDETR_MS_HW)) if args.multi_scale else args.img_w

    cp_bank = None
    if args.copypaste_prob > 0.0:
        cp_bank = ThreeModalCopyPasteBank(train_items, dedup_iou=args.dedup_gt_iou, include_raw_int=False)
        print(f"Loaded {cp_bank.summary()}", flush=True)

    train_ds = PRMLThreeModalDataset(
        train_items,
        load_h,
        load_w,
        train=True,
        dedup_gt_iou=args.dedup_gt_iou,
        copypaste_bank=cp_bank,
        copypaste_prob=args.copypaste_prob,
        zoom_crop_prob=args.zoom_crop_prob,
        zoom_crop_scale=args.zoom_crop_scale,
        rgb_drop_prob=args.rgb_drop_prob,
        ir_drop_prob=args.ir_drop_prob,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = None
    if val_items:
        val_ds = PRMLThreeModalDataset(val_items, args.img_h, args.img_w, train=False, ablation="full")
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=collate_fn)

    param_groups = build_dual_optimizer_groups(rf_args, model, ir_lr_mult=args.ir_lr_mult, lr_fusion=args.lr_fusion)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / float(args.grad_accum))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(round(steps_per_epoch * args.warmup_epochs)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay, tau=100.0)

    if val_loader is not None:
        ev0 = evaluate_rfdetr(model, postprocess, val_loader)
        print(
            f"Ep 00 (init check) | mAP50-95={ev0['all']['mAP50-95']:.5f} (50={ev0['all']['mAP50']:.4f}, 75={ev0['all']['mAP75']:.4f}) "
            f"| auxE={model.backbone[0].injection_energies()}",
            flush=True,
        )

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "loss", "gn", "mAP50-95", "mAP50", "mAP75", "png", "jpg", "auxE", "sec"])

    best_map = -1.0
    best_eval = None
    swa_states: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = monotonic()
        train_ds.copypaste_prob = 0.0 if (args.close_copypaste_epochs > 0 and epoch > args.epochs - args.close_copypaste_epochs) else args.copypaste_prob
        if args.close_mosaic_epochs > 0 and epoch > args.epochs - args.close_mosaic_epochs:
            train_ds.zoom_crop_prob = 0.0
            train_ds.min_crop_scale = 0.78
            train_ds.p_crop = 0.40
            train_ds.rgb_drop_prob = 0.0
            train_ds.ir_drop_prob = min(args.ir_drop_prob, 0.05)
        else:
            train_ds.zoom_crop_prob = args.zoom_crop_prob
            train_ds.min_crop_scale = 0.60
            train_ds.p_crop = 0.70
            train_ds.rgb_drop_prob = args.rgb_drop_prob
            train_ds.ir_drop_prob = args.ir_drop_prob

        model.train()
        criterion.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = gnorm_sum = 0.0
        n_batches = n_opt = 0

        for bi, (imgs, targets) in enumerate(train_loader, 1):
            imgs = imgs.cuda(non_blocking=True)
            if args.multi_scale:
                target_hw = (args.img_h, args.img_w) if epoch > args.epochs - args.close_mosaic_epochs else random.choice(RFDETR_MS_HW)
                if imgs.shape[-2:] != target_hw:
                    imgs = resize_batch_multimodal(imgs, target_hw)
            mask = torch.zeros((imgs.shape[0], imgs.shape[2], imgs.shape[3]), dtype=torch.bool, device=imgs.device)
            nt = NestedTensor(imgs, mask)
            rf_targets = [
                {"labels": t["class_labels"].cuda(non_blocking=True), "boxes": t["boxes"].cuda(non_blocking=True)}
                for t in targets
            ]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(nt, rf_targets)
                loss_dict = criterion(outputs, rf_targets)
                weight_dict = criterion.weight_dict
                loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
            (loss / float(args.grad_accum)).backward()
            loss_sum += float(loss.detach())
            n_batches += 1

            if (bi % args.grad_accum == 0) or (bi == len(train_loader)):
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                gnorm_sum += gn
                n_opt += 1

        avg_loss = loss_sum / max(1, n_batches)
        avg_gn = gnorm_sum / max(1, n_opt)
        energies = model.backbone[0].injection_energies()
        if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
            swa_states.append({k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()})

        if args.full_data:
            dt = monotonic() - t0
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, round(avg_loss, 4), round(avg_gn, 2), "", "", "", "", "", energies, round(dt, 1)])
            print(f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} gn={avg_gn:.1f} | auxE={energies} | {dt:.1f}s", flush=True)
            if epoch == args.epochs:
                torch.save({"epoch": epoch, "arch": "rfdetr_rgbir_dual", "model_state_dict": ema.ema.state_dict()}, run_dir / "weights/last.pt")
        else:
            ev = evaluate_rfdetr(ema.ema, postprocess, val_loader)
            a, p_m, j_m = ev["all"], ev["png_1080p"], ev["jpg_360p"]
            dt = monotonic() - t0
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, round(avg_loss, 4), round(avg_gn, 2), a["mAP50-95"], a["mAP50"], a["mAP75"], p_m["mAP50-95"], j_m["mAP50-95"], energies, round(dt, 1)])
            mark = ""
            if a["mAP50-95"] > best_map:
                best_map = a["mAP50-95"]
                best_eval = ev
                torch.save({"epoch": epoch, "arch": "rfdetr_rgbir_dual", "mAP50-95": best_map, "model_state_dict": ema.ema.state_dict()}, run_dir / "weights/best.pt")
                (run_dir / "best_eval.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
                mark = " *BEST*"
            print(
                f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} gn={avg_gn:.1f} | "
                f"mAP50-95={a['mAP50-95']:.5f} (50={a['mAP50']:.4f}, 75={a['mAP75']:.4f}) | "
                f"PNG={p_m['mAP50-95']:.5f} JPG={j_m['mAP50-95']:.5f} | auxE={energies} | {dt:.1f}s{mark}",
                flush=True,
            )

    if swa_states:
        swa_sd = average_state_dicts(swa_states)
        swa_path = run_dir / "weights/swa.pt"
        if args.full_data:
            torch.save({"epoch": args.epochs, "arch": "rfdetr_rgbir_dual", "swa_count": len(swa_states), "model_state_dict": swa_sd}, swa_path)
            print(f"Saved SWA ({len(swa_states)} eps) -> {swa_path}", flush=True)
        else:
            ema.ema.load_state_dict(swa_sd, strict=True)
            ev_swa = evaluate_rfdetr(ema.ema, postprocess, val_loader)
            sa = ev_swa["all"]
            torch.save({"epoch": args.epochs, "arch": "rfdetr_rgbir_dual", "swa_count": len(swa_states), "mAP50-95": sa["mAP50-95"], "model_state_dict": swa_sd}, swa_path)
            (run_dir / "swa_eval.json").write_text(json.dumps(ev_swa, indent=2) + "\n", encoding="utf-8")
            print(
                f"SWA ({len(swa_states)} eps) | mAP50-95={sa['mAP50-95']:.5f} (50={sa['mAP50']:.4f}, 75={sa['mAP75']:.4f}) | "
                f"PNG={ev_swa['png_1080p']['mAP50-95']:.5f} JPG={ev_swa['jpg_360p']['mAP50-95']:.5f}",
                flush=True,
            )

    if not args.full_data:
        print(f"\n=== DONE! Best mAP50-95 = {best_map:.5f} ===", flush=True)
        if best_eval:
            for cname, cm in best_eval["all"]["per_class"].items():
                print(f"  {cname:12s} | mAP50={cm['mAP50']:.4f} | mAP75={cm['mAP75']:.4f} | mAP50-95={cm['mAP50-95']:.4f}", flush=True)
        # Modality ablation on SWA checkpoint
        ckpt = torch.load(run_dir / "weights/swa.pt", map_location="cpu", weights_only=False)
        ema.ema.load_state_dict(ckpt["model_state_dict"], strict=True)
        ab_report = {}
        for mode in ("full", "rgb_only", "ir_only"):
            ab_ds = PRMLThreeModalDataset(val_items, args.img_h, args.img_w, train=False, ablation=mode)
            ab_loader = DataLoader(ab_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=collate_fn)
            ab_ev = evaluate_rfdetr(ema.ema, postprocess, ab_loader)
            ab_report[mode] = {"mAP50-95": ab_ev["all"]["mAP50-95"], "mAP50": ab_ev["all"]["mAP50"], "mAP75": ab_ev["all"]["mAP75"], "png": ab_ev["png_1080p"]["mAP50-95"], "jpg": ab_ev["jpg_360p"]["mAP50-95"]}
            print(f"  [ablation {mode:8s}] mAP50-95={ab_ev['all']['mAP50-95']:.5f} (50={ab_ev['all']['mAP50']:.4f}, 75={ab_ev['all']['mAP75']:.4f})", flush=True)
        (run_dir / "modality_ablation.json").write_text(json.dumps(ab_report, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def infer_rfdetr_dataset(
    ckpt_path: Path,
    images: list[Path],
    local_cfg: dict | None,
    img_hw: tuple[int, int] = (704, 1280),
    batch_size: int = 6,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    model, _, postprocess, _ = build_rgbir_rfdetr(shape=img_hw, load_pretrained=False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("model") or ck
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    h_in, w_in = img_hw
    g = int(local_cfg["grid"]) if local_cfg else 0
    fw = float(local_cfg["fw"]) if local_cfg else 0.0
    fh = float(local_cfg["fh"]) if local_cfg else 0.0
    p_rules = local_cfg["params"] if local_cfg else None
    edge_margin = 8

    preds_all, shapes_all = [], []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        triplets = [read_three_modal_arrays(p, include_raw_int=False) for p in chunk]
        shapes = [t[0].shape[:2] for t in triplets]
        base_preds = predict_batch_rfdetr(
            model, postprocess, [pack_three_modal_tensor(*t, h_in, w_in) for t in triplets], shapes, max_det=100, conf_thr=0.001
        )
        local_maps = [{} for _ in chunk]
        if local_cfg is not None:
            tile_reqs = []
            for bi, ((h, w), base) in enumerate(zip(shapes, base_preds)):
                if max(h, w) <= 1024:
                    continue
                small = _box_area(base, h, w) < p_rules["small_area"]
                rects = _tile_rects(h, w, g, fw, fh)
                for tile in sorted(set(_cell_index(base[small], h, w, g).tolist())):
                    tile_reqs.append((bi, int(tile), rects[int(tile)]))
            for ts in range(0, len(tile_reqs), batch_size):
                sub = tile_reqs[ts : ts + batch_size]
                ct, cs = [], []
                for bi, _, (x0, y0, x1, y1) in sub:
                    rgb, ir, d = triplets[bi]
                    ct.append(pack_three_modal_tensor(rgb[y0:y1, x0:x1], ir[y0:y1, x0:x1], d[y0:y1, x0:x1], h_in, w_in))
                    cs.append((y1 - y0, x1 - x0))
                tpreds = predict_batch_rfdetr(model, postprocess, ct, cs, max_det=100, conf_thr=0.001)
                for (bi, tile, (x0, y0, x1, y1)), boxes in zip(sub, tpreds):
                    h, w = shapes[bi]
                    if len(boxes):
                        boxes = boxes.copy()
                        boxes[:, :4] += [x0, y0, x0, y0]
                        safe = (
                            ((x0 == 0) | (boxes[:, 0] >= x0 + edge_margin))
                            & ((y0 == 0) | (boxes[:, 1] >= y0 + edge_margin))
                            & ((x1 == w) | (boxes[:, 2] <= x1 - edge_margin))
                            & ((y1 == h) | (boxes[:, 3] <= y1 - edge_margin))
                        )
                        boxes = boxes[safe & (_cell_index(boxes, h, w, g) == tile)]
                    local_maps[bi][tile] = boxes
        for bi, (h, w) in enumerate(shapes):
            pred = fuse_local_tiles(base_preds[bi], local_maps[bi], h, w, g, p_rules, max_det=100) if local_cfg else base_preds[bi]
            preds_all.append(pred.astype(np.float32))
            shapes_all.append((h, w))

    del model
    torch.cuda.empty_cache()
    return preds_all, shapes_all


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("train")
    p.add_argument("--name", required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_RFDETR_WEIGHTS)
    p.add_argument("--train-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/train.txt")
    p.add_argument("--val-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt")
    p.add_argument("--full-data", action="store_true")
    p.add_argument("--jpg-weight", type=float, default=2.0)
    p.add_argument("--rare-rfs", action="store_true")
    p.add_argument("--dedup-gt-iou", type=float, default=0.90)
    p.add_argument("--copypaste-prob", type=float, default=0.45)
    p.add_argument("--close-copypaste-epochs", type=int, default=4)
    p.add_argument("--zoom-crop-prob", type=float, default=0.35)
    p.add_argument("--zoom-crop-scale", type=float, default=0.42)
    p.add_argument("--rgb-drop-prob", type=float, default=0.22)
    p.add_argument("--ir-drop-prob", type=float, default=0.15)
    p.add_argument("--multi-scale", action="store_true")
    p.add_argument("--close-mosaic-epochs", type=int, default=4)
    p.add_argument("--swa-epochs", type=int, default=4)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--img-h", type=int, default=704)
    p.add_argument("--img-w", type=int, default=1280)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lr-encoder", type=float, default=1.5e-4)
    p.add_argument("--ir-lr-mult", type=float, default=1.5)
    p.add_argument("--lr-fusion", type=float, default=3.0e-4)
    p.add_argument("--lr-vit-layer-decay", type=float, default=0.8)
    p.add_argument("--lr-component-decay", type=float, default=0.7)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--grad-clip-norm", type=float, default=5.0)
    p.add_argument("--ema-decay", type=float, default=0.993)
    p.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    if args.stage == "train":
        train(args)


if __name__ == "__main__":
    main()
