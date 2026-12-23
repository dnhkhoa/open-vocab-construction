"""Verify complete detector runs and report AP globally and by annotated source."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory

from .config import ROOT, load_prompts
from .evaluate import evaluate, result_rows, validate_gt


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def evaluation_views(doc, summary, config, categories):
    """The per-source views retain all annotated classes documented for that source."""
    yield "all_sources", doc, summary, set(categories.values())
    for source, settings in config["sources"].items():
        images = [image for image in doc["images"] if image["source"] == source]
        image_ids = {image["id"] for image in images}
        if not images:
            continue
        labels = set(settings["mapping"].values()) & set(categories.values())
        annotations = [ann for ann in doc["annotations"]
                       if ann["image_id"] in image_ids and categories.get(ann["category_id"]) in labels]
        items = [item for item in summary["items"] if item["image_id"] in image_ids]
        yield source, {**doc, "images": images, "annotations": annotations}, {**summary, "items": items}, labels


def evaluate_view(run, view_doc, view_summary):
    with TemporaryDirectory(prefix="source-view-") as folder:
        view = Path(folder)
        ground_truth = view / "ground_truth.json"
        ground_truth.write_text(json.dumps(view_doc))
        items = []
        for index, item in enumerate(view_summary["items"]):
            original = (run / item["json"]).resolve()
            if not original.is_relative_to(run.resolve()):
                raise ValueError("Prediction path escapes run")
            name = f"{index:05d}.json"
            copyfile(original, view / name)
            items.append({**item, "json": name})
        (view / "summary.json").write_text(json.dumps({**view_summary, "items": items}))
        return evaluate(ground_truth, view, "bbox")


def make_report(coco, run, config, partition="val"):
    doc, summary = read_json(coco), read_json(run / "summary.json")
    if partition not in {"val", "test"}:
        raise ValueError("Report partition must be val or test")
    if summary.get("partition") != partition or summary.get("is_mock") or summary.get("exploratory"):
        raise ValueError(f"Expected a completed standard real-model {partition} run")
    labels = {entry.class_id: entry.label for entry in load_prompts(summary["prompts"]).entries}
    valid_images, _ = validate_gt(doc, "bbox", labels)
    if len(valid_images) != len(doc["images"]):
        raise ValueError("Supply a prepared split without quarantined images")
    rows = result_rows(run, summary, valid_images, "bbox", labels)
    count_by_image = Counter(row["image_id"] for row in rows)
    time_points = [item["latency_seconds"] for item in summary["items"][1:]]
    result = {
        "partition": partition,
        "label_status": config["review_status"],
        "checkpoint": summary["detector_config"],
        "ground_truth_sha256": sha256(coco),
        "prediction_summary_sha256": sha256(run / "summary.json"),
        "detector": summary["detector"],
        "prompt_version": summary["prompts"],
        "gpu": summary.get("gpu"),
        "batch_size": summary.get("batch_size"),
        "precision": summary.get("precision"),
        "segmenter": summary.get("segmenter_config"),
        "latency_median_s_excluding_first": median(time_points) if time_points else None,
        "scopes": {},
    }
    for source, subset, selection, supported_labels in evaluation_views(doc, summary, config, labels):
        annotation_counts = Counter(labels[a["category_id"]] for a in subset["annotations"]
                                    if a["category_id"] in labels and not a.get("iscrowd", 0))
        image_ids = {image["id"] for image in subset["images"]}
        prediction_counts = Counter(labels[row["category_id"]] for row in rows if row["image_id"] in image_ids)
        metric = evaluate(coco, run, "bbox") if source == "all_sources" else evaluate_view(run, subset, selection)
        result["scopes"][source] = {
            "images": len(image_ids), "images_without_detections": sum(not count_by_image[i] for i in image_ids),
            "AP50": metric["AP50"], "AP50_95": metric["AP50_95"],
            "classes": [
                {"label": name, "source_annotates": name in supported_labels,
                 "ground_truth_instances": annotation_counts[name], "predictions": prediction_counts[name],
                 "AP50": scores["AP50"] if scores else None,
                 "AP50_95": scores["AP50_95"] if scores else None}
                for name, scores in metric["per_class"].items()
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", choices=("val", "test"), default="val")
    args = parser.parse_args()
    config = read_json(ROOT / "configs/dataset_rebuild_v1.json")
    result = make_report(args.coco, args.run, config, args.partition)
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    columns = ("detector", "prompt_version", "partition", "scope", "images", "label", "source_annotates",
               "ground_truth_instances", "predictions", "AP50", "AP50_95")
    with args.output.with_suffix(".csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for name, scope in result["scopes"].items():
            for row in scope["classes"]:
                writer.writerow({**row, "detector": result["detector"], "prompt_version": result["prompt_version"],
                                 "partition": result["partition"], "scope": name, "images": scope["images"]})


if __name__ == "__main__":
    main()
