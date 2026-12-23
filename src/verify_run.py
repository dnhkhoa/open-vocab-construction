"""Verify exported predictions, segmentation geometry and manifest coverage."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

from pycocotools.mask import area

from .config import load_prompts
from .contracts import clip_box
from .dataset import load_manifest


def verify(run, manifest):
    summary = json.loads((run / "summary.json").read_text())
    prompts = {entry.class_id: entry for entry in load_prompts(summary["prompts"]).entries}
    samples = {sample.image_id: sample for sample in load_manifest(manifest)}
    items = summary["items"]
    if len(items) != len(samples) or set(samples) != {item["image_id"] for item in items}:
        raise ValueError("Run does not cover the whole manifest")
    counts = Counter()
    mask_count, empty_masks, empty_images = 0, 0, 0
    ids = set()
    for item in items:
        sample = samples[item["image_id"]]
        output = json.loads((run / item["json"]).read_text())
        assert output["record_id"] == item["record_id"] == sample.record_id
        assert output["image_id"] == sample.image_id
        assert (output["image_width"], output["image_height"]) == (sample.width, sample.height)
        assert len(output["detections"]) == item["boxes"]
        assert len(output["masks"]) == item["masks"]
        assert output["detector"] == summary["detector"] and output["is_mock"] == summary["is_mock"]
        assert not item["preview"] or (run / item["preview"]).is_file()
        expected_masks = {}
        if not output["detections"]:
            empty_images += 1
        for det in output["detections"]:
            prompt = prompts[det["class_id"]]
            assert det["label"] == prompt.label
            assert 0 <= det["confidence"] <= 1
            box = tuple(det["bbox_xyxy"])
            assert box == clip_box(box, sample.width, sample.height)
            assert det["detection_id"] not in ids
            ids.add(det["detection_id"])
            counts[prompt.label] += 1
            if prompt.segmentation_eligible and summary["segmenter_config"]:
                expected_masks[det["detection_id"]] = det["class_id"]
        assert len(output["masks"]) == len(expected_masks)
        for mask in output["masks"]:
            assert expected_masks.pop(mask["detection_id"]) == mask["class_id"]
            rle = mask["segmentation"]
            assert rle["size"] == [sample.height, sample.width]
            mask_count += 1
            empty_masks += int(area({"size": rle["size"], "counts": rle["counts"].encode("ascii")}) == 0)
    assert len(ids) == summary["boxes"] and mask_count == summary["masks"]
    return {"images": len(items), "boxes": len(ids), "masks": mask_count, "empty_masks": empty_masks,
            "images_without_detection": empty_images, "per_class_predictions": dict(counts),
            "median_pipeline_s_excluding_first": median([item["latency_seconds"] for item in items[1:]] or
                                                        [items[0]["latency_seconds"]]),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.manifest), indent=2))
