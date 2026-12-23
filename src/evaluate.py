"""COCO detection or mask AP, gated on genuine ground-truth annotations."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from .config import load_prompts
from .contracts import clip_box


def validate_gt(doc, kind, class_ids):
    categories = {category["id"]: category["name"] for category in doc["categories"]}
    images = {image["id"]: image for image in doc["images"]}
    if len(images) != len(doc["images"]) or len(categories) != len(doc["categories"]):
        raise ValueError("Duplicate COCO image/category ID")
    if any(categories.get(key) != value for key, value in class_ids.items()):
        raise ValueError("COCO category IDs/names do not match the selected project taxonomy")
    excluded = {key for key, image in images.items()
                if (image.get("status") or "").strip().lower() == "quarantine"}
    annotations = []
    used = set()
    for annotation in doc["annotations"]:
        annotation_id = annotation["id"]
        image = images.get(annotation["image_id"])
        category_id = annotation["category_id"]
        if annotation_id in used or image is None or category_id not in categories:
            raise ValueError(f"Invalid COCO annotation reference: {annotation_id}")
        used.add(annotation_id)
        if category_id not in class_ids or annotation["image_id"] in excluded:
            continue
        x, y, w, h = annotation["bbox"]
        box = (x, y, x + w, y + h)
        clipped = clip_box(box, image["width"], image["height"])
        if box != clipped:
            raise ValueError(f"Invalid COCO box: {annotation_id}")
        if not isfinite(annotation["area"]) or annotation["area"] <= 0:
            raise ValueError(f"Invalid COCO area: {annotation_id}")
        if kind == "segm" and not annotation.get("segmentation"):
            raise ValueError(f"Missing ground-truth mask: {annotation_id}")
        annotations.append(annotation)
    return {key: item for key, item in images.items() if key not in excluded}, annotations


def result_rows(run, summary, images, kind, class_ids):
    covered = set()
    rows = []
    for item in summary["items"]:
        file = (run / item["json"]).resolve()
        if not file.is_relative_to(run.resolve()):
            raise ValueError("Prediction path escapes run")
        output = json.loads(file.read_text())
        image_id = item["image_id"]
        if image_id in covered or image_id not in images or image_id != output["image_id"]:
            raise ValueError(f"Unexpected or duplicate image_id {image_id}")
        image = images[image_id]
        if "record_id" in image and str(image["record_id"]) != output.get("record_id"):
            raise ValueError(f"COCO record_id mismatch for {image_id}")
        if (image["width"], image["height"]) != (output["image_width"], output["image_height"]):
            raise ValueError(f"Width or height mismatch for {image_id}")
        if output["is_mock"] or output["detector"] != summary["detector"]:
            raise ValueError("Run contains a mock or mixed model result")
        covered.add(image_id)
        detections = {d["detection_id"]: d for d in output["detections"]}
        for prediction in output["detections"] if kind == "bbox" else output["masks"]:
            box = detections[prediction["detection_id"]]
            category_id = prediction["class_id"]
            if box["class_id"] != category_id:
                raise ValueError("Mask class does not match the source box")
            if category_id not in class_ids:
                continue
            if box["label"] != class_ids[category_id] or not 0 <= box["confidence"] <= 1:
                raise ValueError("Prediction category or confidence is invalid")
            row = {"image_id": image_id, "category_id": category_id, "score": box["confidence"]}
            if kind == "bbox":
                x1, y1, x2, y2 = box["bbox_xyxy"]
                row["bbox"] = [x1, y1, x2 - x1, y2 - y1]
            else:
                row["segmentation"] = prediction["segmentation"]
            rows.append(row)
    if covered != set(images):
        raise ValueError(f"Incomplete run: {len(covered)} predictions for {len(images)} COCO images")
    return rows


def evaluate(ground_truth, run, kind):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    doc = json.loads(ground_truth.read_text())
    summary = json.loads((run / "summary.json").read_text())
    if summary["is_mock"] or summary["partition"] not in {"val", "test"}:
        raise ValueError("Evaluation requires a non-mock validation or test run")
    if summary.get("exploratory"):
        raise ValueError("Exploratory runs are reserved for qualitative review")
    if kind == "segm" and not summary.get("segmenter_config"):
        raise ValueError("The selected run did not use segmentation")
    allowed = {p.class_id: p.label for p in load_prompts("v3").entries
               if kind == "bbox" or p.segmentation_eligible}
    images, annotations = validate_gt(doc, kind, allowed)
    support = {a["category_id"] for a in annotations if not a.get("iscrowd", 0)}
    if not support:
        raise ValueError("No non-crowd ground truth for the selected evaluation scope")
    rows = result_rows(run, summary, images, kind, allowed)
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = {**doc, "images": list(images.values()), "annotations": annotations, "info": doc.get("info", {})}
        gt.createIndex()
        if rows:
            dt = gt.loadRes(rows)
        else:
            dt = COCO()
            dt.dataset = {"images": list(images.values()), "categories": doc["categories"], "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, kind)
        evaluator.params.catIds = sorted(support)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    per_class = dict.fromkeys(allowed.values())
    for index, key in enumerate(evaluator.params.catIds):
        precision = evaluator.eval["precision"][:, :, index, 0, -1]
        valid, ap50 = precision[precision >= 0], precision[0][precision[0] >= 0]
        if valid.size:
            per_class[allowed[key]] = {"AP50": float(ap50.mean()), "AP50_95": float(valid.mean())}
    return {"benchmark": "provisional", "split": summary["partition"], "iou_type": kind,
            "AP50": float(evaluator.stats[1]), "AP50_95": float(evaluator.stats[0]),
            "evaluated_image_count": len(images), "per_class": per_class,
            "ground_truth_file": str(ground_truth), "prediction_run": str(run)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ground-truth", required=True, type=Path)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--kind", choices=["bbox", "segm"], default="bbox")
    args = cli.parse_args()
    report = evaluate(args.ground_truth, args.run, args.kind)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
