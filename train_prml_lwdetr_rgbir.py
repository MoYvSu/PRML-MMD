"""Dual-Backbone RGB+IR LW-DETR-XLarge-obj365 (ViT-Base 768 + Stride-8/32 Multi-Scale Projector
+ Standard 3-Layer Deformable DETR Non-FDR Decoder + Full 12/12 Objects365 Semantic Warm-Start).

Provides a genuinely heterogeneous 4th detector family orthogonal to all D-FINE / DEIMv2 FDR models.
All multi-scale resolutions are strictly divisible by 64 (16px patch * 4-window partition).
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import random
from time import monotonic

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForObjectDetection
import yaml

from multimodal_config import ROOT
from prml.multimodal_dfine import SpatialRGBIRFusion
from train_prml_dfine_3modal import (
    CLASS_NAMES,
    OBJ365_WARM_MAP,
    ModelEMA,
    PRMLThreeModalDataset,
    ThreeModalCopyPasteBank,
    _read_list,
    average_state_dicts,
    build_train_items,
    collate_fn,
    evaluate,
    resize_batch_multimodal,
    seed_everything,
)

DEFAULT_LWDETR_WEIGHTS = ROOT.parent / "weights/lwdetr-xlarge-obj365"

# LW-DETR Objects365 checkpoint is 0-indexed (0='Person', ..., 183='Tricycle'), i.e. OBJ365_WARM_MAP - 1.
LWDETR_OBJ365_WARM_MAP = {k: [v - 1 for v in vs] for k, vs in OBJ365_WARM_MAP.items()}

# Every (H, W) strictly divisible by 64 (patch_size=16 * num_windows_side=4).
LWDETR_SCALE_HW = [
    (640, 1152),
    (704, 1280),
    (768, 1344),
    (832, 1472),
]


class DualRGBIRLwDetrConvEncoder(nn.Module):
    """Dual ViT-Base (768-dim) + Multi-Scale Projector (Stride-8 P3 & Stride-32 P5) RGB+IR encoder."""

    def __init__(self, rgb_encoder: nn.Module, channels: tuple[int, ...] = (384, 384), grad_ckpt: bool = False):
        super().__init__()
        self.rgb_encoder = rgb_encoder
        self.ir_encoder = copy.deepcopy(rgb_encoder)
        self.grad_ckpt = grad_ckpt
        self.fusions = nn.ModuleList([SpatialRGBIRFusion(c, gate_dim=64, init_rgb_bias=1.73) for c in channels])
        self.register_buffer("imnet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imnet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _encode_one(self, enc: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
        if self.grad_ckpt and self.training and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                lambda inp: enc.projector(enc.backbone(inp).feature_maps), x, use_reentrant=False
            )
        feats = enc.backbone(x).feature_maps
        return enc.projector(feats)

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        rgb01, ir01 = pixel_values[:, 0:3], pixel_values[:, 3:6]
        h, w = rgb01.shape[-2:]

        rgb_present = rgb01.amax(dim=(1, 2, 3), keepdim=True) > 1e-6
        rgb_valid = rgb_present.expand(-1, -1, h, w).to(rgb01.dtype)

        ir_present = ir01.amax(dim=(1, 2, 3), keepdim=True) > 1e-6
        col_nz = (ir01.amax(dim=(1, 2), keepdim=True) > 0.015).to(torch.int32)
        has_left = col_nz.cumsum(dim=-1) > 0
        has_right = col_nz.flip(-1).cumsum(dim=-1).flip(-1) > 0
        ir_valid = (ir_present & has_left & has_right).expand(-1, -1, h, -1).to(rgb01.dtype)

        mean = self.imnet_mean.to(device=pixel_values.device, dtype=pixel_values.dtype)
        std = self.imnet_std.to(device=pixel_values.device, dtype=pixel_values.dtype)
        rgb_n = ((rgb01 - mean) / std) * rgb_valid
        ir_n = ((ir01 - mean) / std) * ir_valid

        rgb_feats = self._encode_one(self.rgb_encoder, rgb_n)
        ir_feats = self._encode_one(self.ir_encoder, ir_n)

        out = []
        for fr, fi, fuse in zip(rgb_feats, ir_feats, self.fusions, strict=True):
            fused = fuse(fr, fi, rgb_valid, ir_valid)
            mask = nn.functional.interpolate(pixel_mask[None].float(), size=fused.shape[-2:]).to(torch.bool)[0]
            out.append((fused, mask))
        return out

    def injection_energies(self) -> list[float]:
        es = [round(f.last_ir_weight, 4) for f in self.fusions]
        while len(es) < 3:
            es.append(0.0)
        return es[:3]


def build_multimodal_lwdetr(
    weights_dir: Path = DEFAULT_LWDETR_WEIGHTS,
    num_labels: int = 12,
    warm_map: dict | None = LWDETR_OBJ365_WARM_MAP,
    grad_ckpt: bool = False,
):
    cfg = AutoConfig.from_pretrained(str(weights_dir), local_files_only=True)
    id2 = getattr(cfg, "id2label", {}) or {}
    cfg.num_labels = num_labels
    cfg.use_kernels = False
    model = AutoModelForObjectDetection.from_pretrained(
        str(weights_dir),
        config=cfg,
        ignore_mismatched_sizes=True,
        local_files_only=True,
        use_kernels=False,
    )

    if warm_map is not None:
        from safetensors.torch import load_file

        if id2:
            print(f"Verified LW-DETR Objects365 warm_map ({len(warm_map)}/12):", flush=True)
            for k, vs in warm_map.items():
                print(f"  cls {k:2d} ({CLASS_NAMES[k]:11s}) <- {[(v, id2.get(v, id2.get(str(v), '?'))) for v in vs]}", flush=True)
        ckpt = load_file(str(weights_dir / "model.safetensors"))
        src_num_classes = None
        for k, v in ckpt.items():
            if (k.endswith("class_embed.bias") or "score_head" in k or "class_embed" in k) and v.ndim == 1 and int(v.shape[0]) in (365, 366, 80):
                src_num_classes = int(v.shape[0])
                break
        if src_num_classes is None:
            src_num_classes = len(id2) or 366
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        msd = model.state_dict()
        copied = 0
        for key, tensor in msd.items():
            if key not in ckpt:
                continue
            src = ckpt[key]
            if src.shape == tensor.shape:
                continue
            if src.shape[0] == src_num_classes and tensor.shape[0] == num_labels:
                with torch.no_grad():
                    if tensor.ndim == 1:
                        tensor.fill_(prior_bias)
                    for dst_c, src_cs in warm_map.items():
                        tensor[dst_c].copy_(src[src_cs].mean(dim=0))
                copied += 1
        assert copied >= 2, f"LW-DETR warm-start failed: copied={copied} tensors (src_num_classes={src_num_classes})"
        print(f"Warm-started {copied} LW-DETR head tensors from {src_num_classes}-class Objects365 (12/12 classes).", flush=True)

    d_mod = int(getattr(cfg, "d_model", 384))
    n_lvls = int(getattr(cfg, "num_feature_levels", 2))
    model.model.backbone = DualRGBIRLwDetrConvEncoder(
        model.model.backbone, channels=tuple([d_mod] * n_lvls), grad_ckpt=grad_ckpt
    )
    return model


def build_lwdetr_param_groups(model: nn.Module, args) -> list[dict]:
    groups = {
        "rgb_vit": ([], args.lr_backbone),
        "ir_vit": ([], args.lr_ir),
        "projector": ([], args.lr_proj),
        "fusions": ([], args.lr_aux),
        "head_dec": ([], args.lr_head),
    }
    total_trainable = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        total_trainable += p.numel()
        if "backbone.fusions" in name:
            groups["fusions"][0].append(p)
        elif "backbone.ir_encoder.backbone" in name:
            groups["ir_vit"][0].append(p)
        elif "backbone.rgb_encoder.backbone" in name:
            groups["rgb_vit"][0].append(p)
        elif "projector" in name:
            groups["projector"][0].append(p)
        else:
            groups["head_dec"][0].append(p)

    covered = sum(sum(p.numel() for p in ps) for ps, _ in groups.values())
    assert covered == total_trainable, f"Param mismatch: {covered} vs {total_trainable}"
    print("LW-DETR-XLarge optimizer groups (100% covered):", flush=True)
    opt_groups = []
    for gname, (ps, lr) in groups.items():
        if ps:
            pm = sum(p.numel() for p in ps) / 1e6
            print(f"  {gname:10s}: {len(ps):3d} tensors ({pm:5.2f}M) | lr={lr:.2e}", flush=True)
            opt_groups.append({"params": ps, "lr": lr})
    return opt_groups


def train(args) -> None:
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)

    run_dir = ROOT / "runs" / args.name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    model = build_multimodal_lwdetr(
        args.weights, num_labels=len(CLASS_NAMES), warm_map=LWDETR_OBJ365_WARM_MAP, grad_ckpt=args.grad_ckpt
    ).cuda()
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    ir_m = sum(p.numel() for n, p in model.named_parameters() if "ir_encoder" in n) / 1e6
    fuse_m = sum(p.numel() for n, p in model.named_parameters() if "backbone.fusions" in n) / 1e6
    print(f"Dual RGB+IR LW-DETR-XLarge: total={total_m:.2f}M, ir={ir_m:.2f}M, fusion={fuse_m:.2f}M", flush=True)

    train_items = build_train_items(args)
    val_items = [(p, None) for p in _read_list(args.val_list)] if not args.full_data else []
    print(f"Training samples: {len(train_items)} (full_data={args.full_data}) | val={len(val_items)}", flush=True)

    resolved = {
        "purpose": "Dual RGB+IR LW-DETR-XLarge-obj365 (ViT-Base 768 + Stride-8/32 + Deformable DETR non-FDR)",
        "arch": "lwdetr_rgbir_dual",
        "pretrained_weights": str(args.weights.resolve()),
        "train_list": str(args.train_list),
        "val_list": str(args.val_list) if args.val_list else None,
        "full_data": args.full_data,
        "jpg_weight": args.jpg_weight,
        "rare_rfs": args.rare_rfs,
        "dedup_gt_iou": args.dedup_gt_iou,
        "copypaste_prob": args.copypaste_prob,
        "close_copypaste_epochs": args.close_copypaste_epochs,
        "zoom_crop_prob": args.zoom_crop_prob,
        "zoom_crop_scale": args.zoom_crop_scale,
        "rgb_drop_prob": args.rgb_drop_prob,
        "ir_drop_prob": args.ir_drop_prob,
        "multi_scale": args.multi_scale,
        "close_mosaic_epochs": args.close_mosaic_epochs,
        "swa_epochs": args.swa_epochs,
        "img_hw": [args.img_h, args.img_w],
        "epochs": args.epochs,
        "batch_size": args.batch,
        "grad_accum": args.grad_accum,
        "grad_ckpt": args.grad_ckpt,
        "lr_backbone": args.lr_backbone,
        "lr_ir": args.lr_ir,
        "lr_proj": args.lr_proj,
        "lr_head": args.lr_head,
        "lr_aux": args.lr_aux,
        "weight_decay": args.weight_decay,
        "grad_clip_norm": args.grad_clip_norm,
        "ema_decay": args.ema_decay,
        "seed": args.seed,
        "train_samples": len(train_items),
        "total_params_m": round(total_m, 2),
    }
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    scale_pool = LWDETR_SCALE_HW
    load_h = max(args.img_h, max(hw[0] for hw in scale_pool)) if args.multi_scale else args.img_h
    load_w = max(args.img_w, max(hw[1] for hw in scale_pool)) if args.multi_scale else args.img_w

    cp_bank = ThreeModalCopyPasteBank(train_items, dedup_iou=args.dedup_gt_iou, include_raw_int=False) if args.copypaste_prob > 0 else None
    if cp_bank is not None:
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
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, collate_fn=collate_fn, drop_last=True)
    val_loader = None
    if not args.full_data:
        val_ds = PRMLThreeModalDataset(val_items, args.img_h, args.img_w, train=False, ablation="full")
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=collate_fn)

    opt_groups = build_lwdetr_param_groups(model, args)
    optimizer = torch.optim.AdamW(opt_groups, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / float(args.grad_accum))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay)

    if not args.full_data:
        ev0 = evaluate(model, val_loader, max_det=args.max_det)
        print(
            f"Ep 00 (zero-shot check) | mAP50-95={ev0['all']['mAP50-95']:.5f} "
            f"(50={ev0['all']['mAP50']:.4f}, 75={ev0['all']['mAP75']:.4f}) | "
            f"aux_energy={model.model.backbone.injection_energies()}",
            flush=True,
        )

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                "epoch",
                "train_loss",
                "grad_norm",
                "mAP50-95",
                "mAP50",
                "mAP75",
                "png_mAP50-95",
                "jpg_mAP50-95",
                "recall@0.25",
                "tiny_matched",
                "aux_energy_s2",
                "aux_energy_s3",
                "aux_energy_s4",
                "epoch_sec",
            ]
        )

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
            rem = max(0, args.epochs - epoch)
            frac = rem / float(max(1, args.close_mosaic_epochs))
            target_ir = min(args.ir_drop_prob, 0.05)
            train_ds.rgb_drop_prob = args.rgb_drop_prob * frac
            train_ds.ir_drop_prob = target_ir + (args.ir_drop_prob - target_ir) * frac
        else:
            train_ds.zoom_crop_prob = args.zoom_crop_prob
            train_ds.min_crop_scale = 0.60
            train_ds.p_crop = 0.70
            train_ds.rgb_drop_prob = args.rgb_drop_prob
            train_ds.ir_drop_prob = args.ir_drop_prob

        model.train()
        loss_sum = gnorm_sum = 0.0
        n_batches = n_opt = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.cuda(non_blocking=True)
            if args.multi_scale:
                target_hw = (args.img_h, args.img_w) if epoch > args.epochs - args.close_mosaic_epochs else random.choice(scale_pool)
                imgs = resize_batch_multimodal(imgs, target_hw)
            labels = [
                {"class_labels": t["class_labels"].cuda(non_blocking=True), "boxes": t["boxes"].cuda(non_blocking=True)}
                for t in targets
            ]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=imgs, labels=labels).loss
            (loss / float(args.grad_accum)).backward()
            loss_sum += float(loss.detach())
            n_batches += 1

            if (b_idx % args.grad_accum == 0) or (b_idx == len(train_loader)):
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                gnorm_sum += gnorm
                n_opt += 1

        avg_loss = loss_sum / max(1, n_batches)
        avg_gn = gnorm_sum / max(1, n_opt)

        if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
            swa_states.append({k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()})

        if not args.full_data:
            ev = evaluate(ema.ema, val_loader, max_det=args.max_det)
            energies = ema.ema.model.backbone.injection_energies()
            a, p_m, j_m = ev["all"], ev["png_1080p"], ev["jpg_360p"]
            dt = monotonic() - t0
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        epoch,
                        round(avg_loss, 4),
                        round(avg_gn, 2),
                        a["mAP50-95"],
                        a["mAP50"],
                        a["mAP75"],
                        p_m["mAP50-95"],
                        j_m["mAP50-95"],
                        a["recall@0.25"],
                        a["tiny_matched"],
                        energies[0],
                        energies[1],
                        energies[2],
                        round(dt, 1),
                    ]
                )
            marker = ""
            if a["mAP50-95"] > best_map:
                best_map = a["mAP50-95"]
                best_eval = ev
                bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema.ema.state_dict().items()}
                torch.save(
                    {"epoch": epoch, "arch": "lwdetr_rgbir_dual", "mAP50-95": best_map, "model_state_dict": bf16_sd},
                    run_dir / "weights/best.pt",
                )
                (run_dir / "best_eval.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
                with open(run_dir / "class_metrics.csv", "w", newline="", encoding="utf-8") as cf:
                    w = csv.writer(cf)
                    w.writerow(["Class", "Instances", "mAP50", "mAP75", "mAP50-95"])
                    for cname, cm in a["per_class"].items():
                        w.writerow([cname, cm["instances"], cm["mAP50"], cm["mAP75"], cm["mAP50-95"]])
                marker = " *BEST*"
            print(
                f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} gn={avg_gn:.1f} | "
                f"mAP50-95={a['mAP50-95']:.5f} (50={a['mAP50']:.4f}, 75={a['mAP75']:.4f}) | "
                f"PNG={p_m['mAP50-95']:.5f} JPG={j_m['mAP50-95']:.5f} | "
                f"R={a['recall@0.25']:.3f} tiny={a['tiny_matched']} | auxE={energies} | {dt:.1f}s{marker}",
                flush=True,
            )
        else:
            dt = monotonic() - t0
            energies = model.model.backbone.injection_energies()
            print(f"Ep {epoch:02d}/{args.epochs} (full_data) | loss={avg_loss:.3f} gn={avg_gn:.1f} | auxE={energies} | {dt:.1f}s", flush=True)
            last_bf16 = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema.ema.state_dict().items()}
            tmp_last = run_dir / "weights/last.pt.tmp"
            torch.save({"epoch": epoch, "arch": "lwdetr_rgbir_dual", "model_state_dict": last_bf16}, tmp_last)
            tmp_last.replace(run_dir / "weights/last.pt")

    if args.full_data or not swa_states:
        last_bf16 = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema.ema.state_dict().items()}
        tmp_last = run_dir / "weights/last.pt.tmp"
        torch.save(
            {"epoch": args.epochs, "arch": "lwdetr_rgbir_dual", "model_state_dict": last_bf16},
            tmp_last,
        )
        tmp_last.replace(run_dir / "weights/last.pt")

    if swa_states:
        swa_sd = average_state_dicts(swa_states)
        swa_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in swa_sd.items()}
        swa_path = run_dir / "weights/swa.pt"
        if not args.full_data:
            ema.ema.load_state_dict(swa_sd, strict=True)
            ev_swa = evaluate(ema.ema, val_loader, max_det=args.max_det)
            sa = ev_swa["all"]
            torch.save(
                {"epoch": args.epochs, "arch": "lwdetr_rgbir_dual", "swa_count": len(swa_states), "mAP50-95": sa["mAP50-95"], "model_state_dict": swa_bf16},
                swa_path,
            )
            (run_dir / "swa_eval.json").write_text(json.dumps(ev_swa, indent=2) + "\n", encoding="utf-8")
            print(
                f"SWA ({len(swa_states)} eps) | mAP50-95={sa['mAP50-95']:.5f} (50={sa['mAP50']:.4f}, 75={sa['mAP75']:.4f}) | "
                f"PNG={ev_swa['png_1080p']['mAP50-95']:.5f} JPG={ev_swa['jpg_360p']['mAP50-95']:.5f}",
                flush=True,
            )
        else:
            torch.save(
                {"epoch": args.epochs, "arch": "lwdetr_rgbir_dual", "swa_count": len(swa_states), "mAP50-95": None, "model_state_dict": swa_bf16},
                swa_path,
            )

    if not args.full_data:
        print(f"\n=== DONE! Best mAP50-95 = {best_map:.5f} ===", flush=True)
        if best_eval:
            for cname, cm in best_eval["all"]["per_class"].items():
                print(f"  {cname:12s} | mAP50={cm['mAP50']:.4f} | mAP75={cm['mAP75']:.4f} | mAP50-95={cm['mAP50-95']:.4f}")
        ckpt = torch.load(run_dir / "weights/best.pt", map_location="cpu", weights_only=False)
        ema.ema.load_state_dict(ckpt["model_state_dict"], strict=True)
        ab_report = {}
        for mode in ("full", "rgb_only", "ir_only"):
            ab_ds = PRMLThreeModalDataset(val_items, args.img_h, args.img_w, train=False, ablation=mode)
            ab_loader = DataLoader(ab_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=collate_fn)
            ab_ev = evaluate(ema.ema, ab_loader, max_det=args.max_det)
            ab_report[mode] = {
                "mAP50-95": ab_ev["all"]["mAP50-95"],
                "mAP50": ab_ev["all"]["mAP50"],
                "mAP75": ab_ev["all"]["mAP75"],
                "png_mAP50-95": ab_ev["png_1080p"]["mAP50-95"],
                "jpg_mAP50-95": ab_ev["jpg_360p"]["mAP50-95"],
                "tiny_matched": ab_ev["all"]["tiny_matched"],
            }
            print(f"  [ablation {mode:8s}] mAP50-95={ab_ev['all']['mAP50-95']:.5f} (50={ab_ev['all']['mAP50']:.4f}, 75={ab_ev['all']['mAP75']:.4f})", flush=True)
        (run_dir / "modality_ablation.json").write_text(json.dumps(ab_report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("train")
    p.add_argument("--name", required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_LWDETR_WEIGHTS)
    p.add_argument("--train-list", type=Path, required=True)
    p.add_argument("--val-list", type=Path, default=None)
    p.add_argument("--full-data", action="store_true")
    p.add_argument("--label-dir", type=Path, default=None)
    p.add_argument("--extra-list", type=Path, default=None)
    p.add_argument("--extra-label-dir", type=Path, default=None)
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
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--img-h", type=int, default=704)
    p.add_argument("--img-w", type=int, default=1280)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lr-backbone", type=float, default=2.5e-5)
    p.add_argument("--lr-ir", type=float, default=4.5e-5)
    p.add_argument("--lr-proj", type=float, default=1.2e-4)
    p.add_argument("--lr-head", type=float, default=1.8e-4)
    p.add_argument("--lr-aux", type=float, default=2.5e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip-norm", type=float, default=5.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--max-det", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
