"""Score person-region ablations on unmodified validation annotations."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from pycocotools.cocoeval import COCOeval

from .cli import write_json
from .compare_prompts import iou
from .config import load_prompts
from .coverage_ap import from_document
from .evaluate import result_rows, validate_gt
from .ppe_roi_run import DISPLAY_CUTOFF, FLOOR, PROFILES
from .validation_report import read_json, sha256
from .validation_thresholds import signature
from .yolo_scale_fusion import xyxy


def evaluate_rows(document, rows, classes):
    support = Counter(a["category_id"] for a in document["annotations"] if not a.get("iscrowd", 0))
    with redirect_stdout(StringIO()):
        ground = from_document(document)
        predicted = ground.loadRes(rows) if rows else from_document({**document, "annotations": []})
        evaluator = COCOeval(ground, predicted, "bbox")
        evaluator.params.catIds = sorted(support)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    def average(precision):
        valid = precision[precision >= 0]
        return float(valid.mean()) if valid.size else None

    per_class = {name: {"gt": support[cat], "AP50": None, "AP50_95": None, "AP_small": None,
                        "tp": 0, "fp": 0, "fn": support[cat]}
                 for cat, name in classes.items()}
    by_category = {cat: i for i, cat in enumerate(evaluator.params.catIds)}
    precision = evaluator.eval["precision"]
    for cat, i in by_category.items():
        per_class[classes[cat]].update(AP50=average(precision[0, :, i, 0, -1]),
                                       AP50_95=average(precision[:, :, i, 0, -1]),
                                       AP_small=average(precision[:, :, i, 1, -1]))
    matched = set()
    for entry in evaluator.evalImgs:
        if entry is None or entry["aRng"] != evaluator.params.areaRng[0]:
            continue
        results = per_class[classes[entry["category_id"]]]
        valid = ~entry["dtIgnore"][0]
        detected = entry["dtMatches"][0] > 0
        results["tp"] += int((valid & detected).sum())
        results["fp"] += int((valid & ~detected).sum())
        matched.update(int(gt_id) for gt_id, hit, ignore in
                       zip(entry["gtIds"], entry["gtMatches"][0], entry["gtIgnore"], strict=True)
                       if hit > 0 and not ignore)
    tp = sum(row["tp"] for row in per_class.values())
    fp = sum(row["fp"] for row in per_class.values())
    gt_count = sum(support.values())
    for row in per_class.values():
        row["fn"] = row["gt"] - row["tp"]
    return {"AP50": float(evaluator.stats[1]), "AP50_95": float(evaluator.stats[0]),
            "AP75": float(evaluator.stats[2]), "AP_small": average(precision[:, :, :, 1, -1]),
            "tp": tp, "fp": fp, "fn": gt_count-tp, "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/gt_count, "fp_per_image": fp/len(document["images"]), "per_class": per_class}, matched


def gt_misses(profile, document, rows, matched, classes):
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    for gt in document["annotations"]:
        if gt.get("iscrowd") or gt["id"] in matched:
            continue
        category = gt["category_id"]
        gt_box = xyxy(gt["bbox"])
        same = other = 0.
        for row in by_image[gt["image_id"]]:
            overlap = iou(gt_box, xyxy(row["bbox"]))
            if category == row["category_id"]:
                same = max(same, overlap)
            else:
                other = max(other, overlap)
        if same >= .5:
            reason = "same_class_already_matched_or_rank_cap"
        elif other >= .5:
            reason = "different_class_iou_at_least_50"
        elif same >= .1:
            reason = "same_class_partial_overlap"
        else:
            reason = "no_near_same_class_detection"
        yield {"profile": profile, "image_id": gt["image_id"], "annotation_id": gt["id"],
               "label": classes[category], "reason": reason, "max_iou_same": same, "max_iou_other": other}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(dataset, runs, previous_full, output):
    coco = dataset / "annotations/instances_val.json"
    digest = sha256(coco)
    classes = {entry.class_id: entry.label for entry in load_prompts("v3").entries}
    doc = read_json(coco)
    images, annotations = validate_gt(doc, "bbox", classes)
    doc = {**doc, "images": list(images.values()), "annotations": annotations, "info": doc.get("info", {})}
    old = read_json(previous_full / "summary.json")
    if old.get("partition") != "val" or old.get("is_mock") or old["detector_config"]["confidence"] != FLOOR:
        raise ValueError("Historical reference must be from the real full-frame validation at the same floor")
    reference = signature(result_rows(previous_full, old, images, "bbox", classes))
    output.mkdir(parents=True, exist_ok=False)
    results, profiles, class_rows, misses, matched_ids = {}, [], [], [], {}
    profiles_available = tuple(profile for profile in PROFILES if (runs / profile / "summary.json").is_file())
    if not set(PROFILES) - {"adaptive"} <= set(profiles_available):
        raise ValueError("Required comparison profiles are missing")
    for profile in profiles_available:
        run = runs / profile
        summary = read_json(run / "summary.json")
        if (summary.get("partition"), summary.get("profile"), summary.get("ground_truth_sha256"),
                summary.get("is_mock"), summary.get("prompts")) != ("val", profile, digest, False, "v3"):
            raise ValueError(f"{profile}: incomplete or incompatible provenance")
        rows = result_rows(run, summary, images, "bbox", classes)
        ranking, _ = evaluate_rows(doc, rows, classes)
        display_rows = [row for row in rows if row["score"] >= DISPLAY_CUTOFF]
        operating, matched = evaluate_rows(doc, display_rows, classes)
        matched_ids[profile] = sorted(matched)
        items = summary["items"]
        latency = np.array([row["latency_seconds"] for row in items]) * 1000
        crops = [row["crop_count"] for row in items]
        factors = {"profile": profile, "images": len(items), "boxes_at_floor": len(rows),
                   "boxes_at_display": len(display_rows), "AP50": ranking["AP50"],
                   "AP50_95": ranking["AP50_95"], "AP75": ranking["AP75"],
                   "AP_small": ranking["AP_small"], "precision_at_025": operating["precision"],
                   "recall_at_025": operating["recall"], "fp_per_image_at_025": operating["fp_per_image"],
                   "p50_ms": float(np.median(latency)), "p95_ms": float(np.percentile(latency, 95)),
                   "mean_crops": float(np.mean(crops)), "images_with_crop": sum(n > 0 for n in crops),
                   "adaptive_second_pass_images": sum(bool(item.get("second_pass_reason")) for item in items)
                   if profile == "adaptive" else None}
        results[profile] = {"factors": factors, "ranking_at_002": ranking, "operating_at_025": operating,
                            "run_summary_sha256": sha256(run / "summary.json")}
        if profile == "full":
            rerun = signature(rows)
            results[profile].update(exact_prior_prediction_parity=rerun == reference,
                                    removed_since_prior=sum((reference-rerun).values()),
                                    added_since_prior=sum((rerun-reference).values()))
        profiles.append(factors)
        for name, val in ranking["per_class"].items():
            point = operating["per_class"][name]
            class_rows.append({"profile": profile, "label": name, "gt": val["gt"], "AP50": val["AP50"],
                               "AP50_95": val["AP50_95"], "AP_small": val["AP_small"],
                               "tp_at_025": point["tp"], "fp_at_025": point["fp"], "fn_at_025": point["fn"]})
        misses.extend(gt_misses(profile, doc, display_rows, matched, classes))
    write_csv(output / "profiles.csv", profiles)
    write_csv(output / "per_class.csv", class_rows)
    if misses:
        write_csv(output / "gt_miss_candidates_at_025.csv", misses)
    write_json(output / "matched_gt_ids_at_025.json", matched_ids)
    write_json(output / "metrics.json", {"partition": "val", "labels": "provisional_source_boxes",
               "ground_truth_sha256": digest, "profiles": results,
               "miss_groups": {p: dict(Counter(m["reason"] for m in misses if m["profile"] == p)) for p in profiles_available}})
    for row in profiles:
        print(row)
    print("Prior full-frame exact parity:", results["full"]["exact_prior_prediction_parity"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("dataset", "runs", "previous-full", "output"):
        cli.add_argument(f"--{field}", type=Path, required=True)
    args = cli.parse_args()
    analyze(args.dataset, args.runs, args.previous_full, args.output)


if __name__ == "__main__":
    main()
