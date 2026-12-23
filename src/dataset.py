"""Load recovered originals or COCO data without changing either source."""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from .contracts import ImageSample


def safe_path(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Image path escapes dataset root: {value}")
    return path


def assert_unique(samples):
    if len({sample.image_id for sample in samples}) != len(samples):
        raise ValueError("Duplicate image_id")
    if len({sample.record_id for sample in samples}) != len(samples):
        raise ValueError("Duplicate record_id")
    return samples


def load_manifest(path, verify_hashes=False):
    path = Path(path)
    samples = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if (row.get("status") or "").strip().lower() == "quarantine":
                continue
            image_path = safe_path(path.parent, row["file_name"])
            if verify_hashes:
                stored = row.get("sha256")
                actual = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if not stored or actual != stored.lower():
                    raise ValueError(f"Manifest checksum mismatch: {image_path.name}")
            samples.append(ImageSample(int(row["coco_image_id"]), row["record_id"], image_path,
                                       int(row["width"]), int(row["height"])))
    return assert_unique(samples)


def load_coco(coco_path, image_root, manifest_path=None):
    document = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    records = {}
    excluded = set()
    if manifest_path:
        with Path(manifest_path).open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                image_id = int(row["coco_image_id"])
                if image_id in records:
                    raise ValueError(f"Duplicate manifest COCO ID: {image_id}")
                records[image_id] = row["record_id"]
                if (row.get("status") or "").strip().lower() == "quarantine":
                    excluded.add(image_id)
    samples = []
    for item in document["images"]:
        image_id = item["id"]
        if image_id in excluded:
            continue
        if manifest_path and image_id not in records:
            raise ValueError(f"COCO image {image_id} missing from manifest")
        record_id = records.get(image_id, item.get("record_id", str(image_id)))
        if (item.get("status") or "").strip().lower() != "quarantine":
            samples.append(ImageSample(image_id, str(record_id), safe_path(image_root, item["file_name"]),
                                       item["width"], item["height"]))
    return assert_unique(samples)


def read_image(sample):
    try:
        with Image.open(sample.path) as handle:
            image = handle.convert("RGB")
    except OSError as exc:
        raise ValueError(f"{sample.record_id}: cannot decode {sample.path}") from exc
    if image.size != (sample.width, sample.height):
        raise ValueError(f"{sample.record_id}: expected {(sample.width, sample.height)}, got {image.size}")
    return image
