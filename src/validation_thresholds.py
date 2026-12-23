"""Compute exploratory AP and operating-point precision/recall on validation only."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from pycocotools.cocoeval import COCOeval

from .config import load_prompts
from .coverage_ap import from_document
from .evaluate import result_rows, validate_gt
from .validation_report import read_json, sha256


def score(doc, rows, classes):
    support = Counter(a["category_id"] for a in doc["annotations"] if not a.get("iscrowd", 0))
    counts = Counter(row["category_id"] for row in rows)
    with redirect_stdout(StringIO()):
        gt = from_document(doc)
        detections = gt.loadRes(rows) if rows else from_document({**doc, "annotations": []})
        ev = COCOeval(gt, detections, "bbox")
        ev.params.catIds = sorted(support)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    per_class = {name: {"gt": support[key], "predictions": counts[key], "AP50": None, "AP50_95": None}
                 for key, name in classes.items()}
    for i, cat in enumerate(ev.params.catIds):
        precision = ev.eval["precision"][:, :, i, 0, -1]
        per_class[classes[cat]].update(
            AP50=float(precision[0][precision[0] >= 0].mean()),
            AP50_95=float(precision[precision >= 0].mean()),
        )
    tp = fp = 0
    for e in ev.evalImgs:
        if e is not None and e["aRng"] == ev.params.areaRng[0]:
            valid = ~e["dtIgnore"][0]
            matched = e["dtMatches"][0] > 0
            tp += int((valid & matched).sum())
            fp += int((valid & ~matched).sum())
    return {"images": len(doc["images"]), "boxes": len(rows),
            "images_without_boxes": len(doc["images"]) - len({row["image_id"] for row in rows}),
            "AP50": float(ev.stats[1]), "AP50_95": float(ev.stats[0]),
            "precision_iou50": tp/(tp+fp) if tp+fp else None,
            "recall_iou50": tp/sum(support.values()),
            "unsupported_class_predictions": sum(counts[key] for key in classes if not support[key]),
            "per_class": per_class}


def signature(rows):
    return Counter((row["image_id"], row["category_id"], tuple(row["bbox"]), row["score"]) for row in rows)


def sweep(ground_truth, run, thresholds, baseline=None):
    doc = read_json(ground_truth)
    summary = read_json(run / "summary.json")
    if summary.get("partition") != "val" or summary.get("is_mock"):
        raise ValueError("Development sweep accepts only real validation predictions")
    classes = {e.class_id:e.label for e in load_prompts(summary["prompts"]).entries}
    if {entry["class_id"] for entry in summary["prompt_entries"]} != set(classes):
        raise ValueError("Expected the full prompt class scope")
    images, annotations = validate_gt(doc, "bbox", classes)
    doc = {**doc, "images": list(images.values()), "annotations": annotations, "info": doc.get("info", {})}
    rows = result_rows(run, summary, images, "bbox", classes)
    floor = summary["detector_config"]["confidence"]
    if not thresholds or min(thresholds) < floor - 1e-8:
        raise ValueError("Sweeping below the original inference floor would silently omit boxes")
    result = {"partition": "val", "status": "development_only_source_labels",
              "ground_truth_sha256": sha256(ground_truth), "run_summary_sha256": sha256(run/"summary.json"),
              "detector": summary["detector"], "detector_config": summary["detector_config"],
              "prompts": summary["prompt_entries"], "sweep": {}}
    if baseline is not None:
        reference = read_json(baseline / "summary.json")
        if reference.get("partition") != "val" or reference.get("is_mock") or reference["detector"] != summary["detector"]:
            raise ValueError("Frozen reference has an incompatible detector or split")
        ref_rows = result_rows(baseline, reference, images, "bbox", classes)
        ref_score = reference["detector_config"]["confidence"]
        ref_sig = signature(ref_rows)
        cut_sig = signature([r for r in rows if r["score"] >= ref_score])
        result["reference"] = {**score(doc, ref_rows, classes), "threshold": ref_score,
                               "exact_prediction_multiset_matches_filtered_rerun": ref_sig == cut_sig,
                               "reference_rows_not_reproduced_exactly": sum((ref_sig-cut_sig).values()),
                               "extra_filtered_rows": sum((cut_sig-ref_sig).values()),
                               "summary_sha256": sha256(baseline/"summary.json")}
    for threshold in thresholds:
        result["sweep"][f"{threshold:.3f}"] = score(doc,[r for r in rows if r["score"] >= threshold],classes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--thresholds", type=float, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(sweep(args.ground_truth,args.run,args.thresholds,args.baseline),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
