"""Compare YOLO-World profiles on validation, or process one unlabeled image."""
import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from PIL import Image

from .cli import save_preview, write_gallery, write_json
from .config import load_prompts
from .contracts import ImageSample
from .dataset import load_coco, read_image
from .models import Sam2, YoloWorld
from .pipeline import run_sample
from .ppe_adaptive import AdaptiveYoloWorld
from .ppe_roi import PersonCropYoloWorld
from .validation_report import sha256
from .yoloworld_multiscale import MultiscaleYoloWorld


PROFILES = ("full", "multiscale", "person-ppe", "person-ppe-torso", "adaptive")
FLOOR = .02
DISPLAY_CUTOFF = .25
WARMUP = 5


def candidate_model(device, profile):
    if profile == "multiscale":
        return MultiscaleYoloWorld(device, score_cutoff=FLOOR, collection_floor=FLOOR)
    if profile == "adaptive":
        return AdaptiveYoloWorld(device, confidence=FLOOR)
    base = YoloWorld(device, confidence=FLOOR)
    return base if profile == "full" else PersonCropYoloWorld(base, torso=profile == "person-ppe-torso")


class DisplayFilter:
    """Filter the returned evidence before visualization and optional segmentation."""

    def __init__(self, detector):
        self.detector = detector
        self.name = detector.name

    def predict(self, sample, image, prompts):
        result = self.detector.predict(sample, image, prompts)
        return replace(result, detections=tuple(
            d for d in result.detections if d.confidence >= DISPLAY_CUTOFF))


def val_samples(dataset):
    coco = dataset / "annotations/instances_val.json"
    manifest = dataset / "manifest.csv"
    samples = load_coco(coco, dataset, manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        expected = {int(row["coco_image_id"]) for row in csv.DictReader(handle)
                    if row["split"] == "val" and (row.get("status") or "").strip().lower() != "quarantine"}
    if len(samples) < WARMUP or {s.image_id for s in samples} != expected:
        raise ValueError("Validation must cover the complete unquarantined manifest split")
    return coco, samples


def metadata(detector, prompts, device, profile, split, segmenter=None):
    import torch

    return {"schema_version": 1, "detector": detector.name, "profile": profile,
            "prompts": prompts.version, "partition": split, "device": device, "batch_size": 1,
            "is_mock": False, "exploratory": True, "detector_config": detector.metadata,
            "segmenter_config": segmenter.metadata if segmenter else None,
            "prompt_entries": [asdict(entry) for entry in prompts.entries],
            "precision": "fp32", "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
            "no_ppe_status": "review_candidate_only"}


def serializable_trace(detector, result):
    trace = getattr(detector, "last_trace", None)
    if trace is None:
        return None
    return {**trace, "view_by_detection": {
        d.detection_id: trace["view_by_detection"][d.detection_id] for d in result.detections}}


def run_validation(dataset, output, device):
    import torch

    coco, samples = val_samples(dataset)
    output.mkdir(parents=True, exist_ok=False)
    prompts = load_prompts("v3")
    detectors = {profile: candidate_model(device, profile) for profile in PROFILES}
    contexts = {
        profile: {**metadata(detector, prompts, device, profile, "val"),
                  "ground_truth_sha256": sha256(coco), "warmup_images": WARMUP,
                  "latency_scope": "synchronized_detector_call_excludes_image_decode_and_export"}
        for profile, detector in detectors.items()
    }
    for profile in PROFILES:
        (output / profile).mkdir()
    items = {profile: [] for profile in PROFILES}
    for sample in samples[:WARMUP]:
        image = read_image(sample)
        for detector in detectors.values():
            detector.predict(sample, image, prompts)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    for index, sample in enumerate(samples):
        image = read_image(sample)
        rotation = index % len(PROFILES)
        for profile in PROFILES[rotation:] + PROFILES[:rotation]:
            detector = detectors[profile]
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            start = perf_counter()
            result = detector.predict(sample, image, prompts)
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            trace = serializable_trace(detector, result)
            filename = f"{index+1:05d}.json"
            write_json(output / profile / filename, {**contexts[profile], **asdict(result),
                       "record_id": sample.record_id, "latency_seconds": seconds, "masks": [],
                       "crop_trace": trace})
            items[profile].append({"image_id": sample.image_id, "record_id": sample.record_id,
                                   "json": filename, "boxes": len(result.detections),
                                   "latency_seconds": seconds,
                                   "crop_count": len(trace["crops"]) if trace else 0,
                                   "second_pass_reason": trace.get("second_pass_reason") if trace else None})
        if index == 0 or (index+1) % 50 == 0 or index+1 == len(samples):
            print(f"{index+1}/{len(samples)} validation images across {len(PROFILES)} profiles", flush=True)
    for profile, profile_items in items.items():
        write_json(output / profile / "summary.json", {**contexts[profile], "items": profile_items,
                   "count": len(profile_items), "boxes": sum(row["boxes"] for row in profile_items)})
    if device.startswith("cuda"):
        write_json(output / "gpu_memory.json", {"gpu": torch.cuda.get_device_name(device),
                   "peak_torch_allocated_bytes_all_profiles": torch.cuda.max_memory_allocated(device),
                   "peak_torch_reserved_bytes_all_profiles": torch.cuda.max_memory_reserved(device)})


def run_image(path, output, device, profile, use_sam):
    prompts = load_prompts("v3")
    with Image.open(path) as image_file:
        sample = ImageSample(path.stem, path.stem, path, *image_file.size)
    detector = candidate_model(device, profile)
    segmenter = Sam2(device) if use_sam else None
    context = {**metadata(detector, prompts, device, profile, "unassigned", segmenter),
               "display_cutoff": DISPLAY_CUTOFF}
    image, result, masks = run_sample(sample, prompts, DisplayFilter(detector), segmenter)
    output.mkdir(parents=True, exist_ok=False)
    reviews = [d.detection_id for d in result.detections if d.label.startswith("no_")]
    write_json(output / "prediction.json", {**context, **asdict(result), "record_id": sample.record_id,
               "masks": [asdict(mask) for mask in masks], "review_candidate_ids": reviews,
               "crop_trace": serializable_trace(detector, result)})
    save_preview(image, result.detections, masks, output / "preview.jpg")
    item = {"image_id": sample.image_id, "record_id": sample.record_id, "boxes": len(result.detections),
            "masks": len(masks), "preview": "preview.jpg", "json": "prediction.json"}
    write_json(output / "summary.json", {**context, "items": [item], "count": 1})
    write_gallery(output, context, [item])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--val-dataset", type=Path)
    inputs.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--sam2", action="store_true")
    args = parser.parse_args()
    if args.val_dataset:
        if args.sam2 or args.profile:
            parser.error("Validation always compares all detection profiles without SAM 2")
        run_validation(args.val_dataset, args.output, args.device)
    else:
        if not args.profile:
            parser.error("--image requires an explicit --profile")
        run_image(args.image, args.output, args.device, args.profile, args.sam2)


if __name__ == "__main__":
    main()
