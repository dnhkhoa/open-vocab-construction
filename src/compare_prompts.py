"""Compare v2/v3 model predictions spatially, without claiming annotation metrics."""
import argparse
import csv
import json
from pathlib import Path


def intersection(left, right):
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    return width * height


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(left, right):
    overlap = intersection(left, right)
    return overlap / (area(left) + area(right) - overlap)


def matched_boxes(left, right):
    candidates = sorted(((iou(a, b), i, j) for i, a in enumerate(left) for j, b in enumerate(right)),
                        reverse=True)
    used_left, used_right = set(), set()
    for overlap, i, j in candidates:
        if overlap < .50:
            break
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
    return len(used_left)


def summarize(old_path, new_path, review_csv):
    before = json.loads((old_path / "summary.json").read_text())
    after = json.loads((new_path / "summary.json").read_text())
    for key in ("detector", "detector_config", "partition", "device", "precision"):
        if before[key] != after[key]:
            raise ValueError(f"Incompatible runs: {key}")
    if (before["prompts"], after["prompts"]) != ("v2", "v3") or before["is_mock"] or after["is_mock"]:
        raise ValueError("Expected real v2 and v3 runs, in that order")
    if [(r["image_id"], r["record_id"]) for r in before["items"]] != [
            (r["image_id"], r["record_id"]) for r in after["items"]]:
        raise ValueError("Prompt runs must cover the same ordered images")
    counts = dict.fromkeys(("v2_images_with_no_vest", "v3_images_with_no_vest", "v2_no_vest_boxes",
                            "v3_no_vest_boxes", "images_gaining_no_vest", "images_losing_no_vest",
                            "v2_v3_no_vest_spatial_matches_at_iou50"), 0)
    review = []
    for a_item, b_item in zip(before["items"], after["items"], strict=True):
        a = json.loads((old_path / a_item["json"]).read_text())
        b = json.loads((new_path / b_item["json"]).read_text())
        old_boxes = [d["bbox_xyxy"] for d in a["detections"] if d["label"] == "no_vest"]
        new_predictions = [d for d in b["detections"] if d["label"] == "no_vest"]
        new_boxes = [d["bbox_xyxy"] for d in new_predictions]
        people = [d["bbox_xyxy"] for d in b["detections"] if d["label"] == "person"]
        counts["v2_images_with_no_vest"] += bool(old_boxes)
        counts["v3_images_with_no_vest"] += bool(new_boxes)
        counts["v2_no_vest_boxes"] += len(old_boxes)
        counts["v3_no_vest_boxes"] += len(new_boxes)
        counts["images_gaining_no_vest"] += bool(new_boxes) and not old_boxes
        counts["images_losing_no_vest"] += bool(old_boxes) and not new_boxes
        counts["v2_v3_no_vest_spatial_matches_at_iou50"] += matched_boxes(old_boxes, new_boxes)
        for detection in new_predictions:
            box = detection["bbox_xyxy"]
            best_person_iou = max((iou(box, person) for person in people), default=0)
            review.append({"image_id": b["image_id"], "record_id": b["record_id"],
                           "detection_id": detection["detection_id"], "confidence": detection["confidence"],
                           "best_iou_with_predicted_person": round(best_person_iou, 4),
                           "bbox_xyxy": json.dumps(box), "preview": b_item["preview"],
                           "review_decision": ""})
    review.sort(key=lambda row: row["best_iou_with_predicted_person"], reverse=True)
    with review_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "record_id", "detection_id", "confidence",
                                                    "best_iou_with_predicted_person", "bbox_xyxy", "preview",
                                                    "review_decision"])
        writer.writeheader()
        writer.writerows(review)
    return {"detector": after["detector"], "images": after["count"], **counts,
            "meaning": "Prediction-to-prediction overlap, not ground-truth performance."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2", type=Path)
    parser.add_argument("v3", type=Path)
    parser.add_argument("--review-csv", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.v2, args.v3, args.review_csv), indent=2))


if __name__ == "__main__":
    main()
