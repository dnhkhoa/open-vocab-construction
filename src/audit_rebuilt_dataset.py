"""Verify candidate image content, annotations, file joins and split assignments."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from .build_dataset import SPLITS, validate_box
from .dataset import load_coco, load_manifest, read_image


def audit(candidate):
    manifest = candidate / "manifest.csv"
    all_samples = {sample.image_id: sample for sample in load_manifest(manifest, verify_hashes=True)}
    manifest_rows = [json.loads(line) for line in (candidate / "manifest.jsonl").read_text().splitlines()]
    records = {row["coco_image_id"]: row for row in manifest_rows}
    assert set(records) == set(all_samples)
    assert len(manifest_rows) == len(records)
    groups, images, hashes, annotation_ids = {}, set(), set(), set()
    result = {}
    for split in SPLITS:
        path = candidate / "annotations" / f"instances_{split}.json"
        doc = json.loads(path.read_text())
        samples = {sample.image_id: sample for sample in load_coco(path, candidate, manifest)}
        assert samples and set(samples).isdisjoint(images)
        images.update(samples)
        categories = {category["id"]: category["name"] for category in doc["categories"]}
        assert set(categories) == set(range(16))
        by_image = {image_id: [] for image_id in samples}
        counts = Counter()
        for row in doc["annotations"]:
            sample = samples[row["image_id"]]
            assert row["id"] not in annotation_ids and row["category_id"] in categories
            annotation_ids.add(row["id"])
            x, y, w, h = row["bbox"]
            validate_box((x, y, x + w, y + h), sample.width, sample.height, rounding=1e-10)
            assert isclose(row["area"], w * h)
            by_image[row["image_id"]].append(row)
            counts[categories[row["category_id"]]] += 1
        for image_id, sample in samples.items():
            assert sample == all_samples[image_id]
            record = records[image_id]
            assert record["split"] == split and record["status"] != "quarantine"
            assert record["sha256"] not in hashes
            hashes.add(record["sha256"])
            assert groups.setdefault(record["group_id"], split) == split
            read_image(sample)
            label = candidate / "labels" / split / (sample.record_id + ".txt")
            lines = label.read_text().splitlines()
            assert len(lines) == len(by_image[image_id]) == record["n_boxes"]
            for line, row in zip(lines, by_image[image_id], strict=True):
                category, cx, cy, nw, nh = line.split()
                assert int(category) == row["category_id"]
                x, y, w, h = row["bbox"]
                normal = ((x + w / 2) / sample.width, (y + h / 2) / sample.height,
                          w / sample.width, h / sample.height)
                assert all(isclose(float(a), b, abs_tol=1e-8) for a, b in zip((cx, cy, nw, nh), normal, strict=True))
        assert len(list((candidate / "labels" / split).glob("*.txt"))) == len(samples)
        assert sum(p.is_file() for p in (candidate / "images" / split).iterdir()) == len(samples)
        result[split] = {"images": len(samples), "boxes": len(doc["annotations"]), "class_instances": counts,
                         "classes_without_instances": sorted(set(categories.values()) - counts.keys())}
    assert images == set(all_samples)
    return {"images": len(images), "unique_image_sha256": len(hashes), "groups": len(groups),
            "split_group_overlap": 0, "missing_labels": 0, "invalid_boxes": 0, "splits": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.candidate), indent=2))
