"""Zero-shot head-to-head benchmark of candidate backbones on PRML-MMD fold_0/val.txt.

Evaluates:
1. D-FINE-XLarge-obj2coco (current 0.574 baseline, 9/12 COCO overlap)
2. RF-DETR-2XLarge (DINOv2-Base, 127M, auto-detects COCO-91 or Objects365-365/366 head)
3. MM-GroundingDINO-Large-All (Swin-Large, 230M, full 12/12 open-vocabulary zero-shot)

Uses exact PRML `BaseValidator.match_predictions` + `ap_per_class` metric.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys
from time import monotonic
import types
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, DFineForObjectDetection, MMGroundingDinoForObjectDetection

from multimodal_config import ROOT
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

CLASS_NAMES = [
    "person",
    "boat",
    "animal",
    "seat",
    "sign",
    "bicycle",
    "car",
    "ball",
    "light",
    "garbage can",
    "uav",
    "tricycle",
]

# COCO 0-indexed (D-FINE-obj2coco) -> PRML-12
COCO80_TO_PRML = {
    0: 0,
    8: 1,
    14: 2, 15: 2, 16: 2, 17: 2, 18: 2, 19: 2, 20: 2, 21: 2, 22: 2, 23: 2,
    13: 3, 56: 3, 57: 3,
    11: 4,
    1: 5,
    2: 6, 5: 6, 7: 6,
    32: 7,
    9: 8,
}

# COCO 1-indexed (91-class DETR / RF-DETR) -> PRML-12
COCO91_TO_PRML = {
    1: 0,
    9: 1,
    16: 2, 17: 2, 18: 2, 19: 2, 20: 2, 21: 2, 22: 2, 23: 2, 24: 2, 25: 2,
    15: 3, 62: 3, 63: 3,
    13: 4,
    2: 5,
    3: 6, 6: 6, 8: 6,
    37: 7,
    10: 8,
}

# Objects365 (1-indexed 1..365) -> PRML-12
OBJ365_1IDX_TO_PRML = {
    1: 0,
    22: 1, 73: 1,
    57: 2, 79: 2, 93: 2, 97: 2, 100: 2, 137: 2, 140: 2, 241: 2,
    3: 3, 25: 3, 48: 3,
    90: 4, 128: 4, 268: 4, 306: 4,
    47: 5,
    6: 6, 127: 6,
    119: 7, 157: 7, 166: 7, 178: 7, 207: 7, 240: 7, 248: 7,
    7: 8, 12: 8, 41: 8,
    45: 9,
    115: 10, 264: 10,
    184: 11,
}

# Objects365 0-indexed (0..364) -> PRML-12
OBJ365_0IDX_TO_PRML = {k - 1: v for k, v in OBJ365_1IDX_TO_PRML.items()}

VALIDATOR_STUB = type("MatchSettings", (), {"iouv": torch.linspace(0.5, 0.95, 10)})()
COCO9_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8]


def load_gt(img_path: Path):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if not lbl.exists():
        return (h, w), np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    txt = lbl.read_text(encoding="utf-8-sig").strip()
    if not txt:
        return (h, w), np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    rows = np.loadtxt(lbl, dtype=np.float32, ndmin=2)
    cls = rows[:, 0].astype(np.int64)
    c = rows[:, 1:5]
    x1 = np.clip(c[:, 0] - c[:, 2] / 2, 0.0, 1.0) * w
    y1 = np.clip(c[:, 1] - c[:, 3] / 2, 0.0, 1.0) * h
    x2 = np.clip(c[:, 0] + c[:, 2] / 2, 0.0, 1.0) * w
    y2 = np.clip(c[:, 1] + c[:, 3] / 2, 0.0, 1.0) * h
    return (h, w), cls, np.stack([x1, y1, x2, y2], axis=1)


def compute_metrics(records, filter_fn=None):
    stats = []
    for rec in records:
        if filter_fn is not None and not filter_fn(rec):
            continue
        gt_cls = torch.from_numpy(rec["gt_cls"]).long()
        gt_xyxy = torch.from_numpy(rec["gt_xyxy"]).float()
        pred_cls = torch.from_numpy(rec["pred_cls"]).long()
        pred_conf = torch.from_numpy(rec["pred_conf"]).float()
        pred_xyxy = torch.from_numpy(rec["pred_xyxy"]).float()
        if len(pred_cls) == 0:
            stats.append((torch.zeros(0, 10, dtype=torch.bool), torch.zeros(0), torch.zeros(0), gt_cls))
            continue
        if len(gt_cls) == 0:
            stats.append((torch.zeros(len(pred_cls), 10, dtype=torch.bool), pred_conf, pred_cls, gt_cls))
            continue
        iou = box_iou(gt_xyxy, pred_xyxy)
        correct = BaseValidator.match_predictions(VALIDATOR_STUB, pred_cls, gt_cls, iou)
        stats.append((correct, pred_conf, pred_cls, gt_cls))

    tp = torch.cat([s[0] for s in stats], 0).numpy()
    conf = torch.cat([s[1] for s in stats], 0).numpy()
    pcls = torch.cat([s[2] for s in stats], 0).numpy()
    tcls = torch.cat([s[3] for s in stats], 0).numpy()
    res = ap_per_class(tp, conf, pcls, tcls, plot=False)
    ap, ap_class = res[5], res[6]
    ap_by_cls = {int(c): float(ap[i].mean()) for i, c in enumerate(ap_class)}
    ap50_by_cls = {int(c): float(ap[i, 0]) for i, c in enumerate(ap_class)}
    m12 = float(np.mean([ap_by_cls.get(c, 0.0) for c in range(12)]))
    m9 = float(np.mean([ap_by_cls.get(c, 0.0) for c in COCO9_CLASSES]))
    m12_50 = float(np.mean([ap50_by_cls.get(c, 0.0) for c in range(12)]))
    return {"map12": m12, "map9": m9, "map12_50": m12_50, "per_cls": ap_by_cls}


def subdomain(p: Path) -> str:
    if p.suffix.lower() == ".jpg":
        return "jpg"
    return "png_6dig" if p.stem.isdigit() and len(p.stem) == 6 else "png_clip"


def bench_dfine(val_paths: list[Path], weights_dir: Path, img_hw=(704, 1280)):
    print(f"\n=== [1] Benchmarking D-FINE-XLarge-obj2coco @ {img_hw} ===", flush=True)
    t0 = monotonic()
    model = DFineForObjectDetection.from_pretrained(str(weights_dir)).cuda().eval()
    h_in, w_in = img_hw
    records = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for p in val_paths:
            (oh, ow), gt_cls, gt_xyxy = load_gt(p)
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            res = cv2.resize(rgb, (w_in, h_in), interpolation=cv2.INTER_AREA if oh > h_in else cv2.INTER_LINEAR)
            x = torch.from_numpy(res.transpose(2, 0, 1)).float().div_(255.0).unsqueeze(0).cuda()
            out = model(pixel_values=x)
            logits = out.logits[0].float().sigmoid()  # (Q, 80)
            boxes = out.pred_boxes[0].float()         # cxcywh norm
            cx, cy, bw, bh = boxes.unbind(-1)
            xyxy = torch.stack([(cx - bw / 2) * ow, (cy - bh / 2) * oh, (cx + bw / 2) * ow, (cy + bh / 2) * oh], -1)
            scores, labels = logits.flatten().topk(300)
            q_idx = labels // logits.shape[-1]
            c_idx = (labels % logits.shape[-1]).cpu().numpy()
            s_np = scores.cpu().numpy()
            b_np = xyxy[q_idx].cpu().numpy()
            keep_c, keep_s, keep_b = [], [], []
            for ci, si, bi in zip(c_idx, s_np, b_np):
                if int(ci) in COCO80_TO_PRML:
                    keep_c.append(COCO80_TO_PRML[int(ci)])
                    keep_s.append(si)
                    keep_b.append(bi)
                    if len(keep_c) >= 100:
                        break
            records.append({
                "sub": subdomain(p),
                "gt_cls": gt_cls, "gt_xyxy": gt_xyxy,
                "pred_cls": np.array(keep_c, dtype=np.int64),
                "pred_conf": np.array(keep_s, dtype=np.float32),
                "pred_xyxy": np.array(keep_b, dtype=np.float32).reshape(-1, 4),
            })
    dt = monotonic() - t0
    del model
    torch.cuda.empty_cache()
    return records, dt


def bench_rfdetr2xl(val_paths: list[Path], ckpt_path: Path, img_hw=(720, 1280)):
    print(f"\n=== [2] Benchmarking RF-DETR-2XLarge ({ckpt_path.name}) @ {img_hw} ===", flush=True)
    t0 = monotonic()
    repo_pkg_dir = ROOT.parent / "tools/rf-detr/src/rfdetr"
    if "rfdetr" not in sys.modules:
        rf_pkg = types.ModuleType("rfdetr")
        rf_pkg.__path__ = [str(repo_pkg_dir)]
        sys.modules["rfdetr"] = rf_pkg
    from rfdetr.models._defaults import MODEL_DEFAULTS
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors, build_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    head_out = int(sd["class_embed.weight"].shape[0])
    ckpt_args = ckpt.get("args", None)
    print(f"  Checkpoint class_embed shape={tuple(sd['class_embed.weight'].shape)} | ckpt_args={getattr(ckpt_args, 'num_classes', None)} | keys={len(sd)}", flush=True)
    if isinstance(ckpt, dict) and "args" in ckpt:
        ca = vars(ckpt["args"]) if not isinstance(ckpt["args"], dict) else ckpt["args"]
        for k in ("encoder", "hidden_dim", "dec_layers", "sa_nheads", "ca_nheads", "dec_n_points", "num_windows", "patch_size", "resolution", "num_classes", "positional_encoding_size", "projector_scale", "out_feature_indexes", "group_detr", "num_queries", "num_select"):
            if k in ca:
                print(f"    ckpt.args.{k} = {ca[k]}")

    d = dataclasses.asdict(MODEL_DEFAULTS)
    d.update({
        "device": "cuda",
        "num_classes": head_out - 1,
        "encoder": "dinov2_windowed_base",
        "vit_encoder_num_layers": 12,
        "pretrained_encoder": None,
        "window_block_indexes": [0, 1, 3, 4, 6, 7, 9, 10],
        "drop_path": 0.0,
        "freeze_encoder": False,
        "layer_norm": True,
        "rms_norm": False,
        "backbone_lora": False,
        "force_no_pretrain": True,
        "gradient_checkpointing": False,
        "pretrain_weights": "local",
        "dual_projector": False,
        "segmentation_head": False,
        "mask_downsample_ratio": 4,
        "aux_loss": True,
        "group_detr": 13,
        "two_stage": True,
        "lite_refpoint_refine": True,
        "bbox_reparam": True,
        "dec_layers": 5,
        "hidden_dim": 512,
        "dim_feedforward": 2048,
        "dropout": 0.0,
        "sa_nheads": 16,
        "ca_nheads": 32,
        "dec_n_points": 4,
        "patch_size": 20,
        "num_windows": 2,
        "projector_scale": ["P4"],
        "out_feature_indexes": [3, 6, 9, 12],
        "positional_encoding_size": 880 // 20,
        "num_queries": 300,
        "num_select": 300,
        "shape": img_hw,
        "resolution": 880,
        "ia_bce_loss": True,
    })
    # Override from ckpt args if present
    if isinstance(ckpt, dict) and "args" in ckpt:
        ca = vars(ckpt["args"]) if not isinstance(ckpt["args"], dict) else ckpt["args"]
        for k in ("encoder", "hidden_dim", "dec_layers", "sa_nheads", "ca_nheads", "dec_n_points", "num_windows", "patch_size", "positional_encoding_size", "projector_scale", "out_feature_indexes", "group_detr", "num_queries", "num_select", "dim_feedforward", "two_stage", "lite_refpoint_refine", "bbox_reparam", "rms_norm", "layer_norm"):
            if k in ca and ca[k] is not None:
                d[k] = ca[k]
        d["num_classes"] = head_out - 1
        d["shape"] = img_hw

    rf_args = SimpleNamespace(**d)
    model = build_model(rf_args)
    loadable = {k: v for k, v in sd.items() if k in model.state_dict() and model.state_dict()[k].shape == v.shape}
    incomp = model.load_state_dict(loadable, strict=False)
    print(f"  Loaded {len(loadable)}/{len(sd)} tensors | missing={len(incomp.missing_keys)} ({incomp.missing_keys[:5]})", flush=True)
    model.cuda().eval()

    if head_out == 91:
        cls_map = COCO91_TO_PRML
    elif head_out == 80:
        cls_map = COCO80_TO_PRML
    elif head_out >= 365:
        # Check if 1-indexed (366) or 0-indexed (365)
        cls_map = OBJ365_1IDX_TO_PRML if head_out == 366 else OBJ365_0IDX_TO_PRML
    else:
        cls_map = COCO91_TO_PRML

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    h_in, w_in = img_hw
    records = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for p in val_paths:
            (oh, ow), gt_cls, gt_xyxy = load_gt(p)
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            res = cv2.resize(rgb, (w_in, h_in), interpolation=cv2.INTER_AREA if oh > h_in else cv2.INTER_LINEAR)
            arr = ((res.astype(np.float32) / 255.0) - mean) / std
            x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).cuda()
            out = model(x)
            logits = out["pred_logits"][0].float().sigmoid()
            boxes = out["pred_boxes"][0].float()
            cx, cy, bw, bh = boxes.unbind(-1)
            xyxy = torch.stack([(cx - bw / 2) * ow, (cy - bh / 2) * oh, (cx + bw / 2) * ow, (cy + bh / 2) * oh], -1)
            scores, labels = logits.flatten().topk(300)
            q_idx = labels // logits.shape[-1]
            c_idx = (labels % logits.shape[-1]).cpu().numpy()
            s_np = scores.cpu().numpy()
            b_np = xyxy[q_idx].cpu().numpy()
            keep_c, keep_s, keep_b = [], [], []
            for ci, si, bi in zip(c_idx, s_np, b_np):
                if int(ci) in cls_map:
                    keep_c.append(cls_map[int(ci)])
                    keep_s.append(si)
                    keep_b.append(bi)
                    if len(keep_c) >= 100:
                        break
            records.append({
                "sub": subdomain(p),
                "gt_cls": gt_cls, "gt_xyxy": gt_xyxy,
                "pred_cls": np.array(keep_c, dtype=np.int64),
                "pred_conf": np.array(keep_s, dtype=np.float32),
                "pred_xyxy": np.array(keep_b, dtype=np.float32).reshape(-1, 4),
            })
    dt = monotonic() - t0
    del model
    torch.cuda.empty_cache()
    return records, dt


def bench_mmgdino(val_paths: list[Path], weights_dir: Path):
    print(f"\n=== [3] Benchmarking MM-GroundingDINO-Large-All (12/12 open-vocab) ===", flush=True)
    t0 = monotonic()
    processor = AutoProcessor.from_pretrained(str(weights_dir))
    model = MMGroundingDinoForObjectDetection.from_pretrained(str(weights_dir)).cuda().eval()
    # Clean concise 12-class prompt aligned with Objects365/V3Det/COCO vocabulary
    prompt_terms = [
        ("person", 0),
        ("boat", 1),
        ("animal", 2), ("bird", 2), ("dog", 2),
        ("chair", 3), ("bench", 3),
        ("traffic sign", 4), ("sign", 4),
        ("bicycle", 5),
        ("car", 6), ("truck", 6),
        ("sports ball", 7), ("ball", 7),
        ("street light", 8), ("traffic light", 8), ("lamp", 8),
        ("trash can", 9), ("garbage can", 9),
        ("drone", 10), ("airplane", 10),
        ("tricycle", 11),
    ]
    text_labels = [[t for t, _ in prompt_terms]]
    term_to_cls = {t: c for t, c in prompt_terms}

    records = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for p in val_paths:
            (oh, ow), gt_cls, gt_xyxy = load_gt(p)
            img = Image.open(p).convert("RGB")
            inputs = processor(images=img, text=text_labels, return_tensors="pt").to("cuda")
            outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs, threshold=0.05, text_threshold=0.05, target_sizes=[(oh, ow)], text_labels=text_labels
            )[0]
            scores = res["scores"].float().cpu().numpy()
            boxes = res["boxes"].float().cpu().numpy()
            labels = res["text_labels"]
            order = np.argsort(-scores)
            keep_c, keep_s, keep_b = [], [], []
            for idx in order:
                lbl = str(labels[idx]).strip().lower()
                cid = term_to_cls.get(lbl, None)
                if cid is None:
                    for t, c in prompt_terms:
                        if t in lbl:
                            cid = c
                            break
                if cid is None:
                    continue
                keep_c.append(cid)
                keep_s.append(float(scores[idx]))
                keep_b.append(boxes[idx])
                if len(keep_c) >= 100:
                    break
            records.append({
                "sub": subdomain(p),
                "gt_cls": gt_cls, "gt_xyxy": gt_xyxy,
                "pred_cls": np.array(keep_c, dtype=np.int64),
                "pred_conf": np.array(keep_s, dtype=np.float32),
                "pred_xyxy": np.array(keep_b, dtype=np.float32).reshape(-1, 4),
            })
    dt = monotonic() - t0
    del model
    torch.cuda.empty_cache()
    return records, dt


def print_report(name: str, records, dt: float):
    m_all = compute_metrics(records)
    m_jpg = compute_metrics(records, lambda r: r["sub"] == "jpg")
    m_p6 = compute_metrics(records, lambda r: r["sub"] == "png_6dig")
    m_pc = compute_metrics(records, lambda r: r["sub"] == "png_clip")
    print(f"\n>>> {name} ({dt:.1f}s) <<<")
    print(f"  12-cls mAP50-95 = {m_all['map12']:.4f} | 9-cls COCO-overlap mAP50-95 = {m_all['map9']:.4f} | 12-cls mAP50 = {m_all['map12_50']:.4f}")
    print(f"  Subdomains (12-cls): jpg={m_jpg['map12']:.4f} | png_6dig={m_p6['map12']:.4f} | png_clip={m_pc['map12']:.4f}")
    per = " | ".join(f"{CLASS_NAMES[c]}:{m_all['per_cls'].get(c, 0.0):.3f}" for c in range(12))
    print(f"  Per-class AP: {per}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-list", type=Path, default=ROOT / "data/splits/kfold5_stratified_s20261210/fold_0/val.txt")
    ap.add_argument("--only", type=str, default="all", choices=["all", "dfine", "rfdetr2xl", "mmgdino"])
    args = ap.parse_args()

    val_paths = [Path(line.strip()) for line in args.val_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(val_paths)} validation images from {args.val_list}", flush=True)

    if args.only in ("all", "dfine"):
        recs, dt = bench_dfine(val_paths, ROOT.parent / "weights/dfine-xlarge-obj2coco")
        print_report("D-FINE-XLarge-obj2coco (62M, 704x1280)", recs, dt)

    if args.only in ("all", "rfdetr2xl"):
        recs, dt = bench_rfdetr2xl(val_paths, ROOT.parent / "weights/rf-detr/rf-detr-xxlarge.pth")
        print_report("RF-DETR-2XLarge (127M, 720x1280)", recs, dt)

    if args.only in ("all", "mmgdino"):
        recs, dt = bench_mmgdino(val_paths, ROOT.parent / "weights/mm-grounding-dino-large-all")
        print_report("MM-GroundingDINO-Large-All (230M, open-vocab 12-cls)", recs, dt)


if __name__ == "__main__":
    main()
