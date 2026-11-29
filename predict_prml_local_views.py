"""Compare single-checkpoint inference views and export a verified Test1000 archive."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from multimodal_config import ROOT
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils.metrics import ap_per_class, box_iou


DEFAULT_WEIGHTS = ROOT / "runs/yolo11m_pretrained_1024_e50/weights/best.pt"
DEFAULT_VALIDATION = ROOT / "data/splits/grouped_80_20_s20261120/val.txt"
DEFAULT_TEST = ROOT / "data/Test1000/visible"
DEFAULT_OUTPUT = ROOT / "runs/local_view"
OPTIONS = dict(imgsz=1024, batch=8, conf=0.001, iou=0.65, max_det=100, device=0, half=False)
LOCAL_MODES = ("local_scores", "local_positions", "local_scores_positions", "local_with_new")
MODES = ("full_1024", "full_1280", *LOCAL_MODES)
RULES = {
    "tiles": "Four overlapping crops, 60% of the source width and 64% of its height, 1024 inference.",
    "small_area": .004,
    "new_box_area": .0015,
    "match_iou": .50,
    "match_min_local_score": .05,
    "artificial_edge_margin_px": 8,
    "score_boost_weight": .60,
    "position_weight": .50,
    "new_box_min_local_score": .20,
    "new_box_score_scale": .70,
}
validator = type("MatchSettings", (), {"iouv": torch.linspace(.5, .95, 10)})()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def box_array(result):
    boxes = result.boxes.data.detach().cpu().numpy()
    return boxes[(boxes[:, 2:4] > boxes[:, :2]).all(axis=1)]


def box_area(boxes, height, width):
    return (boxes[:, 2:4] - boxes[:, :2]).prod(axis=1) / (height * width)


def tile_selection(boxes, height, width):
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
    return (centers[:, 0] >= width / 2).astype(int) + 2 * (centers[:, 1] >= height / 2)


def overlap(left, right):
    return box_iou(torch.from_numpy(left[:, :4]), torch.from_numpy(right[:, :4])).numpy()


class ViewPredictor(DetectionPredictor):
    """Run extra views on the same native seven-channel arrays as the whole image."""

    def __init__(self, extra_size, local_views, **kwargs):
        super().__init__(**kwargs)
        self.extra_size = extra_size
        self.local_views = local_views
        self.view_paths = None
        self.tiles_seen = 0

    def construct_results(self, preds, img, orig_imgs):
        if self.view_paths is None:
            return super().construct_results(preds, img, orig_imgs)
        return [
            self.construct_result(pred, img, array, path)
            for pred, array, path in zip(preds, orig_imgs, self.view_paths, strict=True)
        ]

    def predict_views(self, arrays, paths, size):
        old_size = self.imgsz
        self.imgsz = [size, size]
        self.view_paths = paths
        try:
            tensor = self.preprocess(arrays)
            return [box_array(r) for r in super().postprocess(self.inference(tensor), tensor, arrays)]
        finally:
            self.view_paths = None
            self.imgsz = old_size

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        results = super().postprocess(preds, img, orig_imgs, **kwargs)
        paths = [r.path for r in results]
        for result in results:
            result.view_boxes = {"full_1024": box_array(result)}
            result.local_boxes = {}
        if self.extra_size:
            higher = self.predict_views(orig_imgs, paths, self.extra_size)
            for result, boxes in zip(results, higher, strict=True):
                result.view_boxes["full_1280"] = boxes
        if not self.local_views:
            return results

        requests = []
        for i, (result, array) in enumerate(zip(results, orig_imgs, strict=True)):
            height, width = array.shape[:2]
            if max(height, width) <= OPTIONS["imgsz"]:
                continue
            boxes = result.view_boxes["full_1024"]
            eligible = box_area(boxes, height, width) < RULES["small_area"]
            requested = set(tile_selection(boxes[eligible], height, width))
            tile_width, tile_height = round(.60 * width), round(.64 * height)
            for tile in sorted(requested):
                x = width - tile_width if tile % 2 else 0
                y = height - tile_height if tile // 2 else 0
                rect = (x, y, x + tile_width, y + tile_height)
                requests.append((i, int(tile), rect))
        self.tiles_seen += len(requests)

        for start in range(0, len(requests), OPTIONS["batch"]):
            chunk = requests[start : start + OPTIONS["batch"]]
            crops = [orig_imgs[i][y0:y1, x0:x1] for i, _, (x0, y0, x1, y1) in chunk]
            tile_predictions = self.predict_views(crops, [paths[i] for i, _, _ in chunk], 1024)
            for (i, tile, (x0, y0, x1, y1)), boxes in zip(chunk, tile_predictions, strict=True):
                height, width = orig_imgs[i].shape[:2]
                boxes = boxes.copy()
                boxes[:, :4] += [x0, y0, x0, y0]
                # A box cut by an artificial edge is a poor geometry reference.
                margin = RULES["artificial_edge_margin_px"]
                safe = (
                    ((x0 == 0) | (boxes[:, 0] >= x0 + margin))
                    & ((y0 == 0) | (boxes[:, 1] >= y0 + margin))
                    & ((x1 == width) | (boxes[:, 2] <= x1 - margin))
                    & ((y1 == height) | (boxes[:, 3] <= y1 - margin))
                )
                canonical = tile_selection(boxes, height, width) == tile
                results[i].local_boxes[tile] = boxes[safe & canonical]
        return results


def with_local_views(result, modes):
    """Join detections conservatively in source-image coordinates."""
    base = result.view_boxes["full_1024"]
    height, width = result.orig_shape
    area = box_area(base, height, width)
    primary_tiles = tile_selection(base, height, width)
    scores = base[:, 4].copy()
    positions = base[:, :4].copy()
    extras = []
    for tile, local in result.local_boxes.items():
        idx = np.flatnonzero((area < RULES["small_area"]) & (primary_tiles == tile))
        iou = overlap(base[idx], local)
        same_class = base[idx, 5, None] == local[None, :, 5]
        candidates = np.argwhere(
            same_class & (iou >= RULES["match_iou"]) & (local[None, :, 4] >= RULES["match_min_local_score"])
        )
        by_iou = candidates[np.argsort(-iou[candidates[:, 0], candidates[:, 1]], kind="stable")]
        used_base, used_local = set(), set()
        for left, right in by_iou:
            i = idx[left]
            if i in used_base or right in used_local:
                continue
            used_base.add(i)
            used_local.add(right)
            local_score = local[right, 4]
            if local_score > base[i, 4]:
                scores[i] += RULES["score_boost_weight"] * (local_score - base[i, 4])
                positions[i] += RULES["position_weight"] * (local[right, :4] - base[i, :4])

        if "local_with_new" in modes:
            added = local[
                (box_area(local, height, width) < RULES["new_box_area"])
                & (local[:, 4] >= RULES["new_box_min_local_score"])
            ].copy()
            existing = (overlap(base, added) >= .35) & (base[:, 5, None] == added[None, :, 5])
            added = added[~existing.any(axis=0)]
            added[:, 4] *= RULES["new_box_score_scale"]
            extras.append(added)

    outputs = {}
    for name in modes:
        fused = base.copy()
        if name != "local_positions":
            fused[:, 4] = scores
        if name != "local_scores":
            fused[:, :4] = positions
        if name == "local_with_new":
            fused = np.concatenate((fused, *extras))
        outputs[name] = fused[np.argsort(-fused[:, 4], kind="stable")[:OPTIONS["max_det"]]]
    return outputs


def source_predictions(source, weights, modes):
    model = YOLO(str(weights))
    assert model.model.yaml["channels"] == 7 and model.model.yaml.get("depth_encoding") is None
    local_modes = [m for m in modes if m in LOCAL_MODES]
    predictor = partial(ViewPredictor, extra_size=1280 if "full_1280" in modes else None, local_views=bool(local_modes))
    options = OPTIONS.copy()
    if modes == ("full_1280",):
        options["imgsz"] = 1280
        predictor = partial(ViewPredictor, extra_size=None, local_views=False)
    count = 0
    for result in model.predict(source=str(source), predictor=predictor, stream=True, verbose=False, **options):
        count += 1
        if count % 100 == 0:
            print(f"{count} images, {model.predictor.tiles_seen} local views", flush=True)
        outputs = result.view_boxes
        if options["imgsz"] == 1280:
            outputs = {"full_1280": outputs["full_1024"]}
        elif local_modes:
            outputs.update(with_local_views(result, local_modes))
        yield result, outputs


def evaluation_row(result, predictions):
    image = Path(result.path)
    label = image.parent.parent / "labels" / f"{image.stem}.txt"
    rows = np.loadtxt(label, dtype=np.float32, ndmin=2)
    height, width = result.orig_shape
    centers, half_size = rows[:, 1:3], rows[:, 3:5] / 2
    norm = np.clip(np.column_stack((centers - half_size, centers + half_size)), 0, 1)
    gt = norm * np.array([width, height, width, height], dtype=np.float32)
    gt_classes = rows[:, 0]
    tiny = (norm[:, 2:] - norm[:, :2]).prod(axis=1) < .001
    values = {}
    for mode, pred in predictions.items():
        iou = box_iou(torch.from_numpy(gt), torch.from_numpy(pred[:, :4]))
        correct = BaseValidator.match_predictions(validator, torch.from_numpy(pred[:, 5]), torch.from_numpy(gt_classes), iou)
        used = np.zeros(len(rows), dtype=bool)
        iou = iou.numpy()
        high_conf = pred[:, 4] >= .25
        for index in np.flatnonzero(high_conf):
            available = (gt_classes == pred[index, 5]) & ~used & (iou[:, index] >= .50)
            if available.any():
                used[np.where(available, iou[:, index], -1).argmax()] = True
        values[mode] = (
            (correct.numpy(), pred[:, 4], pred[:, 5], gt_classes),
            {"matched": int(used.sum()), "tiny_matched": int((used & tiny).sum()),
             "false_positives": int(high_conf.sum() - used.sum()), "tiny_targets": int(tiny.sum())},
        )
    return values


def validate(args):
    start = monotonic()
    source = args.validation_list
    lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty validation manifest: {source}")
    smoke = args.stage == "smoke"
    if smoke:
        source = args.output_dir / "smoke_sources.txt"
        png = [path for path in lines if path.lower().endswith(".png")][:6]
        jpg = [path for path in lines if path.lower().endswith(".jpg")][:2]
        lines = list(dict.fromkeys([*png, *jpg, *lines]))[:8]
        source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    results = {mode: [] for mode in MODES}
    counts = {mode: Counter() for mode in MODES}
    count = 0
    for result, outputs in source_predictions(source, args.weights, MODES):
        count += 1
        for mode, (stats, diag) in evaluation_row(result, outputs).items():
            results[mode].append(stats)
            counts[mode].update(diag)
    report = {}
    for mode in MODES:
        columns = [np.concatenate(col) for col in zip(*results[mode])]
        ap = ap_per_class(*columns, plot=False)[5]
        report[mode] = {
            "mAP50-95": float(ap.mean()),
            "mAP50": float(ap[:, 0].mean()),
            "mAP75": float(ap[:, 5].mean()),
            **counts[mode],
        }
        print(mode, report[mode], flush=True)
    if count != len(lines):
        raise ValueError(f"Expected {len(lines)} validation images, read {count}.")
    if smoke:
        return
    ranked = sorted(MODES[1:], key=lambda key: report[key]["mAP50-95"], reverse=True)
    evidence = {"checkpoint_sha256": digest(args.weights), "validation_sha256": digest(args.validation_list),
                "images": count, "options": OPTIONS, "local_rules": RULES, "diagnostic_confidence": .25,
                "seconds": round(monotonic() - start, 2), "ranked_candidates": ranked, "validation": report}
    (args.output_dir / "validation.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("Ranked candidates:", ranked, "| seconds:", evidence["seconds"], flush=True)


def export(args):
    evidence_path = args.output_dir / "validation.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if evidence["checkpoint_sha256"] != digest(args.weights) or evidence["validation_sha256"] != digest(args.validation_list):
        raise ValueError("The weights or validation manifest no longer match validation.json.")
    if evidence["options"] != OPTIONS or evidence["local_rules"] != RULES:
        raise ValueError("The inference configuration no longer matches validation.json.")
    mode = args.mode or evidence["ranked_candidates"][0]
    if mode not in evidence["ranked_candidates"]:
        raise ValueError(f"Mode {mode} is missing from the validation results.")
    report = write_prediction_archive(args, mode)
    report.update(
        validation_sha256=evidence["validation_sha256"],
        validation=evidence["validation"][mode],
        baseline_validation=evidence["validation"]["full_1024"],
    )
    write_export_report(args, report)


def write_prediction_archive(args, mode):
    """Write the competition archive for an explicitly selected inference mode."""
    checkpoint_sha256 = digest(args.weights)
    all_images = {p.name for p in args.test_dir.iterdir() if p.suffix.lower() in (".jpg", ".png")}
    for modality in ("infrared", "depth"):
        assert all_images == {p.name for p in (args.test_dir.parent / modality).iterdir() if p.suffix.lower() in (".jpg", ".png")}
    expected = {f"{Path(name).stem}.txt" for name in all_images}
    assert len(expected) == len(all_images) == 1000
    start = monotonic()
    written = set()
    class_counts = Counter()
    empties, at_cap = 0, 0
    staged, destination = args.output_dir / "results.zip.tmp", args.output_dir / "results.zip"
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for result, outputs in source_predictions(args.test_dir, args.weights, (mode,)):
            name = Path(result.path).stem + ".txt"
            assert name in expected and name not in written
            pred = outputs[mode]
            height, width = result.orig_shape
            corners = np.clip(pred[:, :4] / np.array([width, height, width, height]), 0., 1.)
            xy = (corners[:, :2] + corners[:, 2:]) / 2
            wh = corners[:, 2:] - corners[:, :2]
            keep = (wh > 0).all(axis=1)
            values = np.column_stack((pred[:, 5], xy, wh, pred[:, 4]))[keep]
            assert 0 <= len(values) <= OPTIONS["max_det"] and np.isfinite(values).all()
            assert ((values[:, 0] >= 0) & (values[:, 0] < 12) & (values[:, 0] % 1 == 0)).all()
            assert ((values[:, 1:] >= 0.) & (values[:, 1:] <= 1.)).all()
            records = [f"{int(row[0])} " + " ".join(f"{value:.9g}" for value in row[1:]) for row in values]
            archive.writestr(name, "\n".join(records) + ("\n" if records else ""))
            written.add(name)
            class_counts.update(int(row[0]) for row in values)
            empties += int(not len(values))
            at_cap += int(len(values) == OPTIONS["max_det"])
    assert expected == written
    with ZipFile(staged) as archive:
        assert set(archive.namelist()) == expected and len(archive.namelist()) == 1000 and archive.testzip() is None
    if digest(args.weights) != checkpoint_sha256:
        raise ValueError("Checkpoint changed during inference.")
    staged.replace(destination)
    export_report = {
        "candidate": mode, "checkpoint_sha256": checkpoint_sha256,
        "options": OPTIONS, "local_rules": RULES if mode in LOCAL_MODES else None,
        "files": len(written), "empty_files": empties, "images_at_box_cap": at_cap,
        "boxes": sum(class_counts.values()), "category_box_counts": dict(sorted(class_counts.items())),
        "zip_bytes": destination.stat().st_size, "zip_sha256": digest(destination),
        "seconds": round(monotonic() - start, 2),
    }
    if mode == "full_1280":
        export_report["options"] = {**OPTIONS, "imgsz": 1280}
    return export_report


def write_export_report(args, report):
    (args.output_dir / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "validate", "export", "export-direct"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Trained seven-channel YOLO checkpoint.")
    parser.add_argument("--validation-list", type=Path, default=DEFAULT_VALIDATION, help="Labeled image manifest.")
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST, help="Visible image directory for Test1000.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for validation and export files.")
    parser.add_argument("--mode", choices=MODES[1:], help="Export mode. Defaults to the best validated candidate.")
    args = parser.parse_args()
    if args.stage == "export-direct" and args.mode is None:
        parser.error("export-direct requires an explicit --mode.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.stage == "export":
        export(args)
    elif args.stage == "export-direct":
        write_export_report(args, write_prediction_archive(args, args.mode))
    else:
        validate(args)


if __name__ == "__main__":
    main()
