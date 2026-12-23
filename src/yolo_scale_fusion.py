"""Score class-aware fusion of two YOLO-World resolutions on validation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .compare_prompts import iou
from .config import load_prompts
from .evaluate import result_rows, validate_gt
from .validation_report import read_json, sha256
from .validation_thresholds import score


def xyxy(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def fuse(rows, overlap=.55, max_det=300):
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    output = []
    for detections in by_image.values():
        kept_by_class = defaultdict(list)
        kept = 0
        for row in sorted(detections, key=lambda item: -item["score"]):
            category = row["category_id"]
            current = xyxy(row["bbox"])
            if any(iou(current, prior) >= overlap for prior in kept_by_class[category]):
                continue
            output.append(row)
            kept_by_class[category].append(current)
            kept += 1
            if kept == max_det:
                break
    return output


def evaluate_fusion(ground_truth, first, second, thresholds):
    a, b = [read_json(run / "summary.json") for run in (first, second)]
    if any(run["partition"] != "val" or run["is_mock"] or run["detector"] != "yolo_world" for run in (a, b)):
        raise ValueError("Scale fusion accepts only real YOLO-World validation predictions")
    if a["prompt_entries"] != b["prompt_entries"]:
        raise ValueError("Prompts differ between resolutions")
    settings = [dict(run["detector_config"]) for run in (a, b)]
    resolutions = [config.pop("imgsz") for config in settings]
    if settings[0] != settings[1] or resolutions[0] == resolutions[1]:
        raise ValueError("Expected the same YOLO detector settings at two different resolutions")
    if not thresholds or min(thresholds) < settings[0]["confidence"] - 1e-8:
        raise ValueError("Choose thresholds at or above the inference floor")
    doc = read_json(ground_truth)
    classes = {item.class_id: item.label for item in load_prompts(a["prompts"]).entries}
    images, annotations = validate_gt(doc, "bbox", classes)
    doc = {**doc, "images": list(images.values()), "annotations": annotations,
           "info": doc.get("info", {})}
    combined = []
    for run, meta in ((first, a), (second, b)):
        combined.extend(result_rows(run, meta, images, "bbox", classes))
    fused = fuse(combined)
    return {"partition": "val", "detector": "yolo_world", "status": "development_only_source_labels",
            "ground_truth_sha256": sha256(ground_truth),
            "run_summary_sha256": [sha256(p / "summary.json") for p in (first, second)],
            "resolutions": resolutions, "fusion_iou": .55, "max_det": 300,
            "detector_config": settings[0],
            "sweep": {f"{t:.3f}": score(doc, [r for r in fused if r["score"] >= t], classes)
                      for t in thresholds}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ground-truth", "first", "second"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_fusion(args.ground_truth, args.first, args.second, args.thresholds),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
