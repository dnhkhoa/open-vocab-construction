"""Compare SAM 2 with human GT boxes and detector boxes on reviewed mask annotations."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from pycocotools import mask as mask_utils

from .compare_prompts import iou
from .config import load_prompts
from .contracts import BoxPrompt, coco_xywh_to_xyxy
from .dataset import load_coco, read_image, safe_path
from .evaluate import validate_gt
from .models import Sam2
from .validation_report import read_json, sha256


def instance_rle(segmentation, height, width):
    if isinstance(segmentation, list):
        encoded = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation.get("counts"), list):
        encoded = mask_utils.frPyObjects(segmentation, height, width)
    else:
        encoded = dict(segmentation)
        if isinstance(encoded.get("counts"), str):
            encoded["counts"] = encoded["counts"].encode("ascii")
    if list(encoded["size"]) != [height, width]:
        raise ValueError("Mask size differs from original image")
    return encoded


def match_boxes(truth, detections, threshold=0.50):
    pairs = []
    for i, ref in enumerate(truth):
        for j, pred in enumerate(detections):
            if ref["class_id"] == pred["class_id"]:
                overlap = iou(ref["bbox_xyxy"], pred["bbox_xyxy"])
                if overlap >= threshold:
                    pairs.append((overlap, i, j))
    matches = {}
    used = set()
    for overlap, i, j in sorted(pairs, key=lambda row: (-row[0], row[1], row[2])):
        if i not in matches and j not in used:
            matches[i] = j, overlap
            used.add(j)
    return matches


def predicted_image(run, item, sample, summary, classes):
    document = read_json(safe_path(run, item["json"]))
    if (document["image_id"] != sample.image_id or document["record_id"] != sample.record_id
            or document["image_width"] != sample.width or document["image_height"] != sample.height
            or document["is_mock"] or document["detector"] != summary["detector"]
            or document.get("segmenter_config") != summary["segmenter_config"]):
        raise ValueError(f"Prediction does not match image {sample.image_id} and its run")
    detections = [row for row in document["detections"] if row["class_id"] in classes]
    masks = {row["detection_id"]: row for row in document["masks"] if row["class_id"] in classes}
    if {row["detection_id"] for row in detections} != set(masks):
        raise ValueError("Prediction masks and boxes disagree")
    return detections, masks


def compare(gt_file, dataset, manifest, prediction_run, output, class_names, device):
    doc = read_json(gt_file)
    classes = {p.class_id: p.label for p in load_prompts("v3").entries
               if p.segmentation_eligible and p.label in class_names}
    if set(classes.values()) != set(class_names):
        raise ValueError("Only segmentation-eligible prompt classes can be evaluated")
    images, annotations = validate_gt(doc, "segm", classes)
    samples = {sample.image_id: sample for sample in load_coco(gt_file, dataset, manifest)}
    if set(samples) != set(images):
        raise ValueError("COCO split and manifest disagree")
    summary = read_json(prediction_run / "summary.json")
    if summary["is_mock"] or summary["partition"] not in {"val", "test"} or not summary.get("segmenter_config"):
        raise ValueError("Expected an existing real validation/test run with SAM 2 masks")
    items = {row["image_id"]: row for row in summary["items"]}
    if len(items) != len(summary["items"]) or not set(samples) <= set(items):
        raise ValueError("Prediction run does not cover the reviewed images")
    gt = defaultdict(list)
    for row in annotations:
        if row.get("iscrowd", 0):
            continue
        sample = samples[row["image_id"]]
        encoded = instance_rle(row["segmentation"], sample.height, sample.width)
        if not mask_utils.area(encoded):
            raise ValueError(f'Empty GT mask for annotation {row["id"]}')
        box = coco_xywh_to_xyxy(row["bbox"], sample.width, sample.height)
        gt[row["image_id"]].append({"ann": row["id"], "class_id": row["category_id"],
                                    "bbox_xyxy": box, "mask": encoded})
    if not gt:
        raise ValueError("No eligible reviewed mask instances")
    if output.exists():
        raise FileExistsError(output)
    segmenter = Sam2(device, chunk_size=summary["segmenter_config"]["chunk_size"])
    if segmenter.metadata != summary["segmenter_config"]:
        raise ValueError("Oracle and predictions must use the same SAM 2 configuration")
    rows = []
    unmatched_predictions = 0
    for image_id, sample in samples.items():
        references = gt[image_id]
        detections, masks = predicted_image(prediction_run, items[image_id], sample, summary, classes)
        matches = match_boxes(references, detections)
        unmatched_predictions += len(detections) - len(matches)
        prompts = tuple(BoxPrompt(str(row["ann"]), row["class_id"], row["bbox_xyxy"]) for row in references)
        oracle = segmenter.predict(sample, read_image(sample), prompts) if prompts else ()
        oracle_masks = {m.detection_id: m for m in oracle}
        for index, ref in enumerate(references):
            retrieved = oracle_masks[str(ref["ann"])]
            if retrieved.class_id != ref["class_id"]:
                raise ValueError("Oracle mask class mismatch")
            oracle_rle = instance_rle(retrieved.segmentation, sample.height, sample.width)
            oracle_iou = float(mask_utils.iou([oracle_rle], [ref["mask"]], [0])[0, 0])
            box_iou, predicted_iou = None, 0.0
            if index in matches:
                prediction_index, box_iou = matches[index]
                mask = masks[detections[prediction_index]["detection_id"]]
                if mask["class_id"] != ref["class_id"]:
                    raise ValueError("Matched prediction mask has the wrong class")
                rle = instance_rle(mask["segmentation"], sample.height, sample.width)
                predicted_iou = float(mask_utils.iou([rle], [ref["mask"]], [0])[0, 0])
            rows.append({"image_id": image_id, "annotation_id": ref["ann"],
                         "class": classes[ref["class_id"]], "matched_box_iou": box_iou,
                         "mask_iou_gt_box": oracle_iou, "mask_iou_predicted_box": predicted_iou})
    output.mkdir(parents=True, exist_ok=False)
    with (output / "instances.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    matched = [r for r in rows if r["matched_box_iou"] is not None]
    metrics = {"images": len(samples), "gt_instances": len(rows), "class_names": class_names,
               "match_threshold_box_iou": 0.5, "matched_gt_instances": len(matched),
               "unmatched_predictions": unmatched_predictions,
               "oracle_mean_mask_iou": mean(r["mask_iou_gt_box"] for r in rows),
               "prediction_mean_mask_iou_missing_as_zero": mean(r["mask_iou_predicted_box"] for r in rows),
               "matched_only_oracle_mean_mask_iou": mean(r["mask_iou_gt_box"] for r in matched) if matched else None,
               "matched_only_prediction_mean_mask_iou": mean(r["mask_iou_predicted_box"] for r in matched) if matched else None,
               "gt_sha256": sha256(gt_file), "prediction_summary_sha256": sha256(prediction_run / "summary.json"),
               "sam2": segmenter.metadata, "detector": summary["detector"]}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ground-truth", "dataset", "manifest", "prediction-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    metrics = compare(args.ground_truth, args.dataset, args.manifest, args.prediction_run,
                      args.output, args.classes, args.device)
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
