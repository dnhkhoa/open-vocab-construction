"""Measure paired no_vest AP on validation with fixed detector settings."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .config import ROOT
from .evaluate import result_rows, validate_gt
from .validation_report import read_json, sha256


def measure(doc, predictions):
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = {**doc, "info": doc.get("info", {})}
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**doc, "annotations": []}
            dt.createIndex()
        evaluation = COCOeval(gt, dt, "bbox")
        evaluation.params.catIds = [4]
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return {"AP50": float(evaluation.stats[1]), "AP50_95": float(evaluation.stats[0])}


def prompt_texts(before, after):
    left = {p["class_id"]: p["text"] for p in before["prompt_entries"]}
    right = {p["class_id"]: p["text"] for p in after["prompt_entries"]}
    if 4 not in left or 4 not in right or left[4] == right[4]:
        raise ValueError("Expected two different no_vest prompts")
    if left.keys() != right.keys():
        independent = before["detector"] == "grounding_dino" and set(left) == {4}
        if not independent or before["detector_config"]["prompt_mode"] != "one_phrase_per_forward":
            raise ValueError("The compared vocabularies differ")
    if any(left[key] != right.get(key) for key in left if key != 4):
        raise ValueError("More than the no_vest prompt has changed")
    return left[4], right[4]


def compare(ground_truth, v2, v3, source_config):
    before = read_json(v2 / "summary.json")
    after = read_json(v3 / "summary.json")
    if (before["prompts"], after["prompts"]) != ("v2", "v3"):
        raise ValueError("Expected v2 then v3")
    if any(run["is_mock"] or run["partition"] != "val" for run in (before, after)):
        raise ValueError("Only real validation runs are accepted")
    for key in ("detector", "detector_config", "gpu", "precision", "batch_size"):
        if before[key] != after[key]:
            raise ValueError(f"Detector settings differ: {key}")
    if after.get("exploratory") or (before.get("exploratory") and (
            before["detector"] != "grounding_dino" or len(before["prompt_entries"]) != 1
            or before["detector_config"].get("confidence") != 0.35)):
        raise ValueError("Unsupported exploratory configuration")
    texts = prompt_texts(before, after)
    doc = read_json(ground_truth)
    images, annotations = validate_gt(doc, "bbox", {4: "no_vest"})
    eligible_sources = {src for src, settings in source_config["sources"].items()
                        if "no_vest" in settings["mapping"].values()}
    selected = {key for key, image in images.items() if image["source"] in eligible_sources}
    annotations = [row for row in annotations if row["image_id"] in selected]
    subset = {**doc, "images": [images[key] for key in sorted(selected)], "annotations": annotations}
    support = sum(not row.get("iscrowd", 0) for row in annotations)
    if not support:
        raise ValueError("No no_vest annotations to evaluate")
    result = {"detector": before["detector"], "label_status": source_config["review_status"],
              "image_count": len(selected), "sources": sorted(eligible_sources), "gt_instances": support,
              "ground_truth_sha256": sha256(ground_truth), "comparison": "no_vest only",
              "v2_vocabulary_size": len(before["prompt_entries"]),
              "v3_vocabulary_size": len(after["prompt_entries"]),
              "checkpoint": before["detector_config"]}
    for name, run, path, prompt in zip(("v2", "v3"), (before, after), (v2, v3), texts, strict=True):
        rows = [row for row in result_rows(path, run, images, "bbox", {4: "no_vest"})
                if row["image_id"] in selected]
        result[name] = {"prompt": prompt, "boxes": len(rows), **measure(subset, rows)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("coco", "v2", "v3"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(ROOT / "configs/dataset_rebuild_v1.json")
    print(json.dumps(compare(args.coco, args.v2, args.v3, config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
