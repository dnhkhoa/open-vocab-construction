"""Build an auditable annotation pool and provisional detection candidate."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
import itertools
import json
from math import isfinite
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import Image
import yaml

from .config import ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
CSS_CLASSES = ("Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
               "Safety Cone", "Safety Vest", "machinery", "vehicle")
PICTOR_CLASSES = ("hat", "vest", "worker")
PRIORITY = {"train": 0, "val": 1, "test": 2}


@dataclass
class SourceImage:
    source: str
    split: str
    source_path: Path
    annotation_file: Path | None
    labels: list[tuple[int, tuple[float, ...]]]
    sha: str
    width: int
    height: int
    fingerprint: int
    errors: list[str] = field(default_factory=list)
    record_id: str = ""
    old_id: int | None = None
    group_id: str = ""
    candidate_split: str | None = None
    exclusion: str | None = None


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def fingerprint(image):
    gray = image.convert("L")
    h = list(gray.resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data())
    v = list(gray.resize((8, 9), Image.Resampling.LANCZOS).get_flattened_data())
    bits = itertools.chain((h[r * 9 + c] > h[r * 9 + c + 1] for r in range(8) for c in range(8)),
                           (v[r * 8 + c] > v[(r + 1) * 8 + c] for r in range(8) for c in range(8)))
    result = 0
    for bit in bits:
        result = (result << 1) | bit
    return result


def validate_box(xyxy, width, height, rounding=0.001):
    x1, y1, x2, y2 = xyxy
    if not all(map(isfinite, xyxy)) or x2 <= x1 or y2 <= y1:
        raise ValueError("non-finite or degenerate box")
    if x1 < -width * rounding or y1 < -height * rounding or x2 > width * (1 + rounding) or y2 > height * (1 + rounding):
        raise ValueError("box exceeds image bounds")
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("empty box after clipping small rounding error")
    return x1, y1, x2 - x1, y2 - y1


def read_source_images(source, config, raw, classes):
    root = raw / config["root"]
    layout = config["layout"]
    rows = []
    if layout == "pictor_approach1":
        annotation_index = {}
        for split in SPLITS:
            annotation = raw / "pictor_approach1" / ({"val": "valid"}.get(split, split) + ".txt")
            for number, line in enumerate(annotation.read_text(encoding="utf-8-sig").splitlines(), 1):
                name, *fields = line.strip().split("\t")
                if name in annotation_index or not (root / name).is_file():
                    raise ValueError(f"Duplicate or missing Pictor source image at {annotation}:{number}")
                annotation_index[name] = (split, annotation, fields, number)
        for path in sorted(root.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                split, annotation, fields, number = annotation_index.get(path.name, ("unassigned", None, [], None))
                rows.append((split, path, annotation, fields, number))
        source_classes = PICTOR_CLASSES
    else:
        source_classes = CSS_CLASSES
        if layout == "images_labels_split":
            source_classes = yaml.safe_load((root / "data.yaml").read_text())["names"]
            if isinstance(source_classes, dict):
                source_classes = [source_classes[i] for i in range(len(source_classes))]
        for split in config["counts"]:
            disk_split = "valid" if split == "val" and layout == "split_images_labels" else split
            images = root / disk_split / "images" if layout == "split_images_labels" else root / "images" / disk_split
            labels = root / disk_split / "labels" if layout == "split_images_labels" else root / "labels" / disk_split
            images = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            orphan = set(labels.glob("*.txt")) - {labels / (file.stem + ".txt") for file in images}
            if orphan:
                raise ValueError(f"Orphan label files in {labels}: {len(orphan)}")
            for path in images:
                annotation = labels / (path.stem + ".txt")
                fields = annotation.read_text().splitlines() if annotation.is_file() else []
                rows.append((split, path, annotation if annotation.is_file() else None, fields, None))
    if set(source_classes) != set(config["mapping"]):
        raise ValueError(f"Class mapping differs from {source} source taxonomy")
    class_ids = {i: classes[config["mapping"][name]] for i, name in enumerate(source_classes)}
    result = []
    for split, path, annotation, fields, line_number in rows:
        with Image.open(path) as image:
            width, height = image.size
            frame_hash = fingerprint(image)
        errors = [] if annotation else ["missing_source_annotation"]
        labels = []
        for number, row in enumerate(fields, 1):
            if not row.strip():
                continue
            try:
                if layout == "pictor_approach1":
                    x1, y1, x2, y2, key = row.split(",")
                    coords = tuple(float(x) for x in (x1, y1, x2, y2))
                else:
                    key, x, y, w, h = row.split()
                    x, y, w, h = map(float, (x, y, w, h))
                    coords = ((x - w / 2) * width, (y - h / 2) * height,
                              (x + w / 2) * width, (y + h / 2) * height)
                labels.append((class_ids[int(key)], validate_box(coords, width, height)))
            except (ValueError, KeyError) as exc:
                location = f"{line_number}:{number}" if line_number else str(number)
                errors.append(f"{location}: {exc}")
        result.append(SourceImage(source, split, path, annotation, labels, digest(path), width, height,
                                  frame_hash, errors))
    if Counter(img.split for img in result) != config["counts"]:
        raise ValueError(f"Unexpected source split counts for {source}: {Counter(img.split for img in result)}")
    return result


def historical_images(manifest, images):
    references = {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            path = manifest.parent / row["file_name"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Historical validation changed: {path}")
            with Image.open(path) as image:
                historical = SourceImage(row["source"], "val", path, None, [], row["sha256"],
                                         *image.size, fingerprint(image), record_id=row["record_id"],
                                         old_id=int(row["coco_image_id"]))
            references[(row["source"], row["sha256"])] = historical
    reused = set()
    for image in images:
        historical = references.get((image.source, image.sha))
        if historical and historical.old_id not in reused and image.split == "val":
            image.record_id, image.old_id = historical.record_id, historical.old_id
            reused.add(historical.old_id)
        else:
            suffix = sha256(image.source_path.as_posix().encode()).hexdigest()[:20]
            image.record_id = f"{image.source}_{suffix}"
    return [row for row in references.values() if row.old_id not in reused]


def dedup_groups(images):
    parents = list(range(len(images)))

    def head(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        a, b = head(i), head(j)
        parents[max(a, b)] = min(a, b)

    keys = {}
    for i, image in enumerate(images):
        ids = [("sha256", image.sha)]
        if image.source == "css" and ".rf." in image.source_path.name:
            ids.append(("css_original_name", image.source_path.name.split(".rf.", 1)[0]))
        for key in ids:
            if key in keys:
                union(i, keys[key])
            else:
                keys[key] = i
    for i, left in enumerate(images):
        x = left.fingerprint
        for j in range(i):
            right = images[j]
            if (x ^ right.fingerprint).bit_count() <= 4:
                a, b = left.width * right.height, right.width * left.height
                if 100 * abs(a - b) <= 2 * max(a, b):
                    union(i, j)
    groups = defaultdict(list)
    for i, image in enumerate(images):
        groups[head(i)].append(image)
    return groups.values()


def prepare_candidate(groups):
    for group in groups:
        group_id = min(img.record_id for img in group)
        for img in group:
            img.group_id = group_id
            if img.errors:
                img.exclusion = "source_annotation_review"
        valid = [img for img in group if not img.errors and img.split in SPLITS]
        if not valid:
            continue
        old = {img.old_id for img in group if img.old_id is not None}
        anchors = [img for img in valid if img.old_id in old and img.annotation_file is not None]
        # Unmatched historical rows have no labels and never enter the candidate.
        valid = [img for img in valid if img.annotation_file is not None]
        if old:
            keep = anchors
            for img in valid:
                if img not in keep:
                    img.exclusion = "near_or_exact_duplicate_of_historical_val"
            for img in keep:
                img.candidate_split = "val"
            continue
        if not valid:
            continue
        original_split = max((img.split for img in valid), key=PRIORITY.__getitem__)
        selected = sorted((img for img in valid if img.split == original_split),
                          key=lambda img: (img.source, img.source_path.as_posix()))
        target_split = original_split
        if original_split == "val" and all(img.source == "construction_ppe" for img in selected):
            target_split = "test" if int(sha256(group_id.encode()).hexdigest()[:8], 16) % 2 else "val"
        seen = set()
        for img in selected:
            if img.sha in seen:
                img.exclusion = "exact_duplicate"
            elif target_split in {"val", "test"} and seen:
                img.exclusion = "same_group_in_eval"
            else:
                img.candidate_split = target_split
                seen.add(img.sha)
        for img in valid:
            if img.candidate_split is None and img.exclusion is None:
                img.exclusion = "group_conflict_with_held_out_split"


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_manifest(directory, rows):
    fields = ["coco_image_id", "record_id", "file_name", "source", "width", "height", "sha256",
              "source_path", "source_annotation", "source_split", "split", "group_id", "status",
              "candidate_exclusion", "n_boxes", "review_errors"]
    with (directory / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (directory / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(directory, images, classes, candidate):
    directory.mkdir(parents=True)
    (directory / "annotations").mkdir()
    blobs = defaultdict(list)
    records = []
    next_id = 0
    count_by_source = Counter()
    for ordinal, image in enumerate(images, 1000):
        split = image.candidate_split if candidate else "pool"
        if split is None:
            continue
        relative = Path("images") / split / (image.record_id + image.source_path.suffix.lower())
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image.source_path, path)
        image_id = image.old_id if image.old_id is not None else ordinal
        labels = image.labels if not image.errors else []
        status = "quarantine" if image.errors else "source_labels_unreviewed"
        item = {"id": image_id, "file_name": relative.as_posix(), "width": image.width, "height": image.height,
                "record_id": image.record_id, "source": image.source, "group_id": image.group_id, "status": status}
        annotations = []
        yolo = []
        for category, (x, y, w, h) in labels:
            next_id += 1
            annotations.append({"id": next_id, "image_id": image_id, "category_id": category,
                                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
            normal = ((x + w / 2) / image.width, (y + h / 2) / image.height, w / image.width, h / image.height)
            yolo.append(str(category) + " " + " ".join(f"{q:.9f}" for q in normal))
        if candidate:
            label_path = directory / "labels" / split / (image.record_id + ".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(yolo) + ("\n" if yolo else ""), encoding="utf-8")
        blobs[split].append((item, annotations))
        count_by_source[image.source] += 1
        records.append({"coco_image_id": image_id, "record_id": image.record_id,
                        "file_name": relative.as_posix(), "source": image.source, "width": image.width,
                        "height": image.height, "sha256": image.sha, "source_path": str(image.source_path.relative_to(ROOT)),
                        "source_annotation": str(image.annotation_file.relative_to(ROOT)) if image.annotation_file else None,
                        "source_split": image.split, "split": split, "group_id": image.group_id, "status": status,
                        "candidate_exclusion": image.exclusion, "n_boxes": len(labels),
                        "review_errors": " | ".join(image.errors)})
    categories = [{"id": key, "name": name} for name, key in sorted(classes.items(), key=lambda row: row[1])]
    split_report = {}
    for split, data in blobs.items():
        annotations = [row for _, group in data for row in group]
        json_write(directory / "annotations" / f"instances_{split}.json",
                   {"info": {"description": "Source labels; semantic review pending"},
                    "images": [item for item, _ in data], "annotations": annotations, "categories": categories})
        split_report[split] = {"images": len(data), "boxes": len(annotations),
                               "sources": Counter(item["source"] for item, _ in data),
                               "instances": Counter(categories[ann["category_id"]]["name"] for ann in annotations)}
    write_manifest(directory, records)
    if candidate:
        with (directory / "dataset.yaml").open("w") as stream:
            yaml.safe_dump({**{split: f"images/{split}" for split in SPLITS},
                            "names": {v: k for k, v in classes.items()}}, stream, sort_keys=False)
    return {"images": len(records), "boxes": next_id, "by_source": count_by_source, "splits": split_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Compute groups and counts without exporting datasets")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/dataset_rebuild_v1.json").read_text())
    classes = {name: key for key, name, *_ in json.loads((ROOT / "configs/taxonomy.json").read_text())["categories"]}
    raw = ROOT / "data/raw/source_recovery"
    output = ROOT / "data/processed"
    images = [image for name, spec in config["sources"].items()
              for image in read_source_images(name, spec, raw, classes)]
    historical = historical_images(ROOT / "data/recovered_validation/manifest.csv", images)
    groups = dedup_groups(images + historical)
    prepare_candidate(groups)
    report = {"config": config, "raw_images": len(images),
              "source_image_counts": {src: Counter(img.split for img in images if img.source == src)
                                      for src in config["sources"]},
              "raw_valid_box_counts": {src: sum(len(img.labels) for img in images if img.source == src)
                                       for src in config["sources"]},
              "historical_val_matches": Counter(img.source for img in images if img.old_id is not None),
              "historical_val_unmatched": Counter(img.source for img in historical),
              "exclusions": Counter(img.exclusion for img in images if img.exclusion),
              "excluded_by_source": {src: Counter(img.exclusion for img in images if img.exclusion and img.source == src)
                                     for src in config["sources"]},
              "candidate_images_by_source_split": {src: Counter(img.candidate_split for img in images
                                                                 if img.candidate_split and img.source == src)
                                                   for src in config["sources"]}}
    if args.plan:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    output.mkdir(parents=True, exist_ok=True)
    versions = config["pool_version"], config["version"]
    if any((output / version).exists() for version in versions):
        raise FileExistsError("Both destination version directories must be new")
    with TemporaryDirectory(prefix=".build-", dir=output) as temporary:
        staging = Path(temporary)
        report["pool"] = export(staging / versions[0], images, classes, candidate=False)
        report["candidate"] = export(staging / versions[1], images, classes, candidate=True)
        report["raw_file_digests"] = {"construction_ppe_archive_sha256": digest(raw / "construction-ppe-official.zip"),
                                      "pictor_labels_sha256": {f.name: digest(f) for f in sorted((raw / "pictor_approach1").glob("*.txt"))}}
        for version in versions:
            json_write(staging / version / "build_report.json", report)
        for version in versions:
            os.rename(staging / version, output / version)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
