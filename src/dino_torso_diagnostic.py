"""Validation-only geometry probe for DINO no_vest, with predicted YOLO person boxes."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .cli import write_json
from .config import load_prompts
from .contracts import ImageSample
from .dataset import read_image
from .evaluate import result_rows, validate_gt
from .models import GroundingDino
from .ppe_roi import Candidate, MAX_PEOPLE, PERSON_SCORE, merge_views, person_views, restore_candidate
from .ppe_roi_analysis import evaluate_rows
from .ppe_roi_run import val_samples
from .validation_report import read_json, sha256
from .validation_thresholds import signature
from .yolo_scale_fusion import xyxy


def full_pass(model, image, sample, prompts, _people):
    return [Candidate(d, d.bbox_xyxy, "full") for d in model.predict(sample, image, prompts).detections]


def crop_pass(model, image, sample, prompts, people):
    cropped, accepted = [], 0
    for row in people:
        views = person_views(xyxy(row["bbox"]), sample.width, sample.height, torso=True)
        if not views:
            continue
        view = views[-1]
        accepted += 1
        name = f"torso_{accepted}"
        crop = image.crop(view.bounds)
        child = ImageSample(sample.image_id, f"{sample.record_id}:{name}", sample.path, *crop.size)
        for detection in model.predict(child, crop, prompts).detections:
            saved = restore_candidate(detection, view, name)
            if saved:
                cropped.append(saved)
        if accepted == MAX_PEOPLE:
            break
    return cropped, accepted


def rows_for(image_id, candidates, category):
    for candidate in candidates:
        a, b, c, d = candidate.box
        yield {"image_id": image_id, "category_id": category, "score": candidate.detection.confidence,
               "bbox": [a, b, c-a, d-b]}


def probe(dataset, yolo, previous_dino, output, device):
    import torch

    coco, samples = val_samples(dataset)
    doc = read_json(coco)
    base_prompts = load_prompts("v3")
    entry = next(p for p in base_prompts.entries if p.label == "no_vest")
    person = next(p for p in base_prompts.entries if p.label == "person")
    prompts = replace(base_prompts, entries=(entry,))
    category = {entry.class_id: entry.label}
    images, annotations = validate_gt(doc, "bbox", category)
    doc = {**doc, "images": list(images.values()), "annotations": annotations, "info": doc.get("info", {})}
    proposals = read_json(yolo / "summary.json")
    prior = read_json(previous_dino / "summary.json")
    if proposals.get("profile") != "full" or proposals.get("ground_truth_sha256") != sha256(coco):
        raise ValueError("Require person proposals from the paired validation full-image YOLO run")
    for run in (proposals, prior):
        if run.get("partition") != "val" or run.get("is_mock") or run.get("prompts") != "v3":
            raise ValueError("Require real v3 validation predictions")
    people = {key: [] for key in images}
    for row in result_rows(yolo, proposals, images, "bbox", {person.class_id: person.label}):
        if row["score"] >= PERSON_SCORE:
            people[row["image_id"]].append(row)
    for rows in people.values():
        rows.sort(key=lambda row: -row["score"])
    baseline = result_rows(previous_dino, prior, images, "bbox", category)
    output.mkdir(parents=True, exist_ok=False)
    model = GroundingDino(device, confidence=.20, text_threshold=.25)
    if model.metadata != prior["detector_config"]:
        raise ValueError("Live DINO configuration does not match pinned validation reference")

    def timed(function, image, sample):
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        start = perf_counter()
        result = function(model, image, sample, prompts, people[sample.image_id])
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        return result, (perf_counter()-start)*1000

    for sample in samples[:5]:
        image = read_image(sample)
        timed(full_pass, image, sample)
        timed(crop_pass, image, sample)
    predictions = {"dino_full": [], "dino_torso_only": [], "dino_full_plus_torso": []}
    timing = []
    for index, sample in enumerate(samples, 1):
        image = read_image(sample)
        full, full_ms = timed(full_pass, image, sample)
        (crops, region_count), crop_ms = timed(crop_pass, image, sample)
        timing.append({"image_id": sample.image_id, "regions": region_count, "full_ms": full_ms,
                       "crop_ms": crop_ms})
        for name, candidates in zip(predictions, (full, merge_views(crops), merge_views(full+crops)),
                                    strict=True):
            predictions[name].extend(rows_for(sample.image_id, candidates, entry.class_id))
        if index == 1 or index % 50 == 0 or index == len(samples):
            print(f"{index}/{len(samples)} DINO no_vest validation images", flush=True)

    def stats(values):
        return {"p50_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95))}

    profiled = {name: {"AP": evaluate_rows(doc, rows, category)[0],
                       "operating": evaluate_rows(doc, [r for r in rows if r["score"] >= .35], category)[0],
                       "boxes": len(rows)} for name, rows in predictions.items()}
    new, old = signature(predictions["dino_full"]), signature(baseline)
    result = {"partition": "val", "label": entry.label, "prompt": entry.text, "ground_truth_sha256": sha256(coco),
              "images": len(samples), "device": device, "gpu": torch.cuda.get_device_name(device),
              "config": model.metadata, "collection_floor": .20, "display_cutoff": .35, "routes": profiled,
              "full_signature_parity": new == old, "extra_full_rows": sum((new-old).values()),
              "missing_full_rows": sum((old-new).values()), "images_with_crop": sum(r["regions"] > 0 for r in timing),
              "num_regions": sum(r["regions"] for r in timing),
              "full_no_vest_only_latency": stats([r["full_ms"] for r in timing]),
              "extra_crop_latency_all_images": stats([r["crop_ms"] for r in timing]),
              "dino_full_plus_crop_latency": stats([r["full_ms"]+r["crop_ms"] for r in timing])}
    write_json(output / "metrics.json", result)
    write_json(output / "predictions.json", predictions)
    write_json(output / "timing.json", timing)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dataset", "yolo", "previous-dino", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    probe(args.dataset, args.yolo, args.previous_dino, args.output, "cuda:0")


if __name__ == "__main__":
    main()
