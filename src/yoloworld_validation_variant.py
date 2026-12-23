"""Run a pinned YOLO-World development variant on a dataset's validation split."""
import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch

from .cli import write_json
from .config import load_prompts
from .dataset import load_coco
from .models import YoloWorld
from .pipeline import run_sample
from .validation_report import read_json, sha256


def build_prompts(prompt_file):
    baseline = load_prompts("v3")
    if not prompt_file:
        return baseline
    overrides = read_json(prompt_file)
    names = {entry.label for entry in baseline.entries}
    if not isinstance(overrides, dict) or set(overrides) - names:
        raise ValueError("Prompt overrides must preserve every baseline class and ID")
    if any(not isinstance(value, str) or not value.strip() for value in overrides.values()):
        raise ValueError("Prompt overrides must be nonempty text")
    entries = tuple(replace(row, text=overrides.get(row.label, row.text)) for row in baseline.entries)
    if len({row.text for row in entries}) != len(entries):
        raise ValueError("YOLO text prompts must remain unique")
    return replace(baseline, entries=entries)


def run_variant(dataset, output, image_size, prompt_file, confidence):
    coco = dataset / "annotations/instances_val.json"
    manifest = dataset / "manifest.csv"
    samples = load_coco(coco, dataset, manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        val_ids = {int(row["coco_image_id"]) for row in csv.DictReader(handle)
                   if row["split"] == "val" and row.get("status") != "quarantine"}
    if not samples or {sample.image_id for sample in samples} != val_ids:
        raise ValueError("Validation image IDs and the locked manifest disagree")
    prompts = build_prompts(prompt_file)
    output.mkdir(parents=True, exist_ok=False)
    detector = YoloWorld("cuda:0", confidence=confidence, image_size=image_size)
    metadata = {"schema_version": 1, "detector": detector.name, "prompts": "v3", "partition": "val",
                "device": "cuda:0", "batch_size": 1, "is_mock": False, "exploratory": True,
                "detector_config": detector.metadata, "segmenter_config": None, "torch": str(torch.__version__),
                "precision": "fp32", "gpu": torch.cuda.get_device_name(0),
                "prompt_entries": [asdict(entry) for entry in prompts.entries],
                "variant": {"prompt_sha256": sha256(prompt_file) if prompt_file else None,
                            "ground_truth_sha256": sha256(coco)}}
    items = []
    for index, sample in enumerate(samples, 1):
        start = perf_counter()
        _, result, _ = run_sample(sample, prompts, detector)
        duration = perf_counter() - start
        filename = f"{index:05d}.json"
        body = {**metadata, "record_id": sample.record_id, "latency_seconds": duration,
                **asdict(result), "masks": []}
        write_json(output / filename, body)
        items.append({"record_id": sample.record_id, "image_id": sample.image_id, "json": filename,
                      "preview": None, "boxes": len(result.detections), "masks": 0,
                      "latency_seconds": duration})
        if index == 1 or index % 75 == 0 or index == len(samples):
            print(f"{index}/{len(samples)} images; {sum(item['boxes'] for item in items)} boxes", flush=True)
    write_json(output / "summary.json", {**metadata, "items": items, "count": len(items),
                                         "boxes": sum(item["boxes"] for item in items), "masks": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=.02)
    args = parser.parse_args()
    if args.imgsz < 64 or not 0 < args.confidence <= 1:
        parser.error("Choose a valid image size and confidence threshold")
    run_variant(args.dataset,args.output,args.imgsz,args.prompts,args.confidence)


if __name__ == "__main__":
    main()
