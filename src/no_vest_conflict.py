"""Validation-only ablation of a single vest/no_vest conflict rule."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .compare_prompts import iou
from .config import ROOT
from .evaluate import result_rows, validate_gt
from .prompt_ablation import measure
from .validation_report import read_json, sha256


def xyxy(row):
    x, y, w, h = row["bbox"]
    return x, y, x + w, y + h


def compare(gt_file, run, source_config):
    doc = read_json(gt_file)
    summary = read_json(run / "summary.json")
    if summary["is_mock"] or summary["partition"] != "val" or summary.get("exploratory"):
        raise ValueError("Expected a standard real-model validation baseline")
    images, annotations = validate_gt(doc, "bbox", {3: "vest", 4: "no_vest"})
    sources = {key for key, value in source_config["sources"].items() if "no_vest" in value["mapping"].values()}
    selected = {image_id for image_id, image in images.items() if image["source"] in sources}
    annotations = [a for a in annotations if a["category_id"] == 4 and a["image_id"] in selected]
    support = sum(not a.get("iscrowd", 0) for a in annotations)
    if not support:
        raise ValueError("No reviewed-scope no_vest support")
    subset = {**doc, "images": [images[key] for key in sorted(selected)], "annotations": annotations}
    rows = [r for r in result_rows(run, summary, images, "bbox", {3: "vest", 4: "no_vest"})
            if r["image_id"] in selected]
    min_vest_score, conflict_threshold = 0.65, 0.50
    positive = defaultdict(list)
    absence = []
    for row in rows:
        if row["category_id"] == 3 and row["score"] >= min_vest_score:
            positive[row["image_id"]].append(xyxy(row))
        elif row["category_id"] == 4:
            absence.append(row)
    kept, removed = [], []
    for row in absence:
        overlap = max((iou(xyxy(row), other) for other in positive[row["image_id"]]), default=0)
        if overlap >= conflict_threshold:
            removed.append({**row, "max_iou_with_vest": overlap})
        else:
            kept.append(row)
    return {"detector": summary["detector"], "prompts": summary["prompts"], "image_count": len(selected),
            "sources": sorted(sources), "gt_instances": support, "ground_truth_sha256": sha256(gt_file),
            "metric_scope": "exploratory_validation_source_labels_no_vest",
            "rule": {"minimum_vest_score": min_vest_score, "minimum_box_iou": conflict_threshold},
            "baseline": {"boxes": len(absence), **measure(subset, absence)},
            "filtered": {"boxes": len(kept), **measure(subset, kept)}, "removed": removed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    source_config = read_json(ROOT / "configs/dataset_rebuild_v1.json")
    print(json.dumps(compare(args.coco, args.run, source_config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
