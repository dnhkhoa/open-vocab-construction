"""Supplemental AP using each class only on sources that annotate it."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import mean

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .config import ROOT, load_prompts
from .evaluate import result_rows, validate_gt
from .validation_report import read_json, sha256


def from_document(doc):
    source = COCO()
    source.dataset = doc
    source.createIndex()
    return source


def measure(ground_truth, run, config, partition):
    raw, summary = read_json(ground_truth), read_json(run / "summary.json")
    if summary.get("partition") != partition or summary.get("is_mock") or summary.get("exploratory"):
        raise ValueError(f"Expected a standard real-model {partition} run")
    classes = {p.class_id: p.label for p in load_prompts(summary["prompts"]).entries}
    images, annotations = validate_gt(raw, "bbox", classes)
    predictions = result_rows(run, summary, images, "bbox", classes)
    allowed_by_source = {key: set(value["mapping"].values()) for key, value in config["sources"].items()}
    if any(image["source"] not in allowed_by_source for image in images.values()):
        raise ValueError("Unknown annotation source")
    gt_by_class = defaultdict(list)
    rows_by_class = defaultdict(list)
    for row in annotations:
        gt_by_class[row["category_id"]].append(row)
    for row in predictions:
        rows_by_class[row["category_id"]].append(row)
    reports = []
    with redirect_stdout(StringIO()):
        for category, label in classes.items():
            selected = {key for key, image in images.items() if label in allowed_by_source[image["source"]]}
            refs = [item for item in gt_by_class[category] if item["image_id"] in selected]
            boxes = [item for item in rows_by_class[category] if item["image_id"] in selected]
            support = sum(not item.get("iscrowd", 0) for item in refs)
            row = {"class_id": category, "label": label, "eligible_images": len(selected),
                   "source_label_instances": support, "predictions": len(boxes),
                   "predictions_outside_scope": len(rows_by_class[category]) - len(boxes),
                   "AP50": None, "AP50_95": None}
            if support:
                doc = {"images": [images[key] for key in sorted(selected)], "categories": raw["categories"],
                       "annotations": refs, "info": raw.get("info", {})}
                truth = from_document(doc)
                detection = truth.loadRes(boxes) if boxes else from_document({**doc, "annotations": []})
                score = COCOeval(truth, detection, "bbox")
                score.params.catIds = [category]
                score.evaluate()
                score.accumulate()
                score.summarize()
                row.update(AP50=float(score.stats[1]), AP50_95=float(score.stats[0]))
            reports.append(row)
    supported = [row for row in reports if row["source_label_instances"]]
    if not supported:
        raise ValueError("No covered classes with GT")
    return {"partition": partition, "detector": summary["detector"], "prompt_version": summary["prompts"],
            "label_status": config["review_status"], "ground_truth_sha256": sha256(ground_truth),
            "method": "Macro-average of class AP; each class covers all photos from declared annotation sources",
            "supported_classes": len(supported), "AP50": mean(row["AP50"] for row in supported),
            "AP50_95": mean(row["AP50_95"] for row in supported), "per_class": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--partition", choices=("val", "test"), required=True)
    args = parser.parse_args()
    config = read_json(ROOT / "configs/dataset_rebuild_v1.json")
    print(json.dumps(measure(args.ground_truth, args.run, config, args.partition), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
