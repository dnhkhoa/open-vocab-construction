import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from src.compare_prompts import iou, matched_boxes
from src.config import load_prompts
from src.contracts import (ImageSample, MaskResult, build_result, clip_box, coco_xywh_to_xyxy,
                           normalized_cxcywh_to_xyxy, undo_letterbox)
from src.dataset import load_coco, load_manifest, read_image, safe_path
from src.evaluate import evaluate, validate_gt
from src.pipeline import MockDetector, run_sample


class GeometryTests(unittest.TestCase):
    def test_normalized_non_square(self):
        self.assertEqual(normalized_cxcywh_to_xyxy((.5, .5, .5, .5), 800, 200), (200, 50, 600, 150))

    def test_prediction_pairing_one_to_one(self):
        box = [0, 0, 10, 10]
        self.assertEqual(iou(box, [10, 0, 20, 10]), 0.0)
        self.assertEqual(matched_boxes([box], [box, box]), 1)

    def test_coco_xywh(self):
        self.assertEqual(coco_xywh_to_xyxy((50, 10, 30, 20), 800, 200), (50, 10, 80, 30))

    def test_letterbox(self):
        self.assertEqual(undo_letterbox((160, 280, 480, 360), .8, 0, 240, 800, 200),
                         (200, 50, 600, 150))

    def test_clipping_empty_and_nan(self):
        self.assertEqual(clip_box((-1, -2, 18, 32), 10, 20), (0, 0, 10, 20))
        self.assertIsNone(clip_box((1, 1, 1, 5), 10, 20))
        with self.assertRaises(ValueError):
            clip_box((float("nan"), 0, 5, 10), 10, 20)


class DatasetAndPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "image.jpg"
        Image.new("RGB", (80, 20)).save(self.image)
        self.sample = ImageSample(42, "source_id", self.image, 80, 20)
        self.prompts = load_prompts("v3")

    def test_manifest_coco_id_and_quarantine(self):
        manifest = self.root / "manifest.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows([["coco_image_id", "record_id", "file_name", "width", "height", "status"],
                              [42, "source_id", "image.jpg", 80, 20, "active"],
                              [43, "q", "missing.jpg", 80, 20, "quarantine"]])
        coco = self.root / "coco.json"
        coco.write_text(json.dumps({"images": [{"id": 42, "file_name": "image.jpg", "width": 80, "height": 20},
                                               {"id": 43, "file_name": "missing.jpg", "width": 80, "height": 20}]}))
        self.assertEqual(load_manifest(manifest), [self.sample])
        self.assertEqual(load_coco(coco, self.root, manifest), [self.sample])

    def test_bad_path_and_size(self):
        with self.assertRaises(ValueError):
            safe_path(self.root, "../escape.png")
        with self.assertRaises(ValueError):
            read_image(ImageSample(42, "source_id", self.image, 80, 21))
        with self.assertRaises(ValueError):
            read_image(ImageSample(43, "unknown", self.root / "absent.jpg", 80, 20))

    def test_mock_id_and_eligibility(self):
        class Segmenter:
            def predict(self, sample, image, boxes):
                return tuple(MaskResult(b.detection_id, b.class_id, {"size": [20, 80], "counts": ""}, 1)
                             for b in boxes)

        _, det, masks = run_sample(self.sample, self.prompts, MockDetector(), Segmenter())
        self.assertEqual(det.detector_name, "MOCK")
        self.assertEqual(det.image_id, 42)
        self.assertEqual(len(det.detections), 13)
        self.assertEqual(len(masks), 10)
        self.assertTrue(all(not box.label.startswith("no_") for box in det.detections
                            if box.detection_id in {mask.detection_id for mask in masks}))
        json.dumps(asdict(det), allow_nan=False)

    def test_empty_is_success(self):
        _, det, masks = run_sample(self.sample, self.prompts, MockDetector(empty=True))
        self.assertEqual(det.detections, ())
        self.assertEqual(masks, ())

    def test_inference_failure_propagates(self):
        class BrokenDetector:
            def predict(self, sample, image, prompts):
                raise RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            run_sample(self.sample, self.prompts, BrokenDetector())

    def test_invalid_confidence(self):
        with self.assertRaisesRegex(ValueError, "confidence"):
            build_result(self.sample, "MOCK", [(self.prompts.entries[0], 2, (0, 0, 1, 1), None)])

    def test_stale_mask_id_is_rejected(self):
        class BrokenSegmenter:
            def predict(self, sample, image, boxes):
                return (MaskResult("other", 0, {}, .8),)
        with self.assertRaisesRegex(ValueError, "detection IDs"):
            run_sample(self.sample, self.prompts, MockDetector(), BrokenSegmenter())


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.gt = self.root / "gt.json"
        self.categories = {p.class_id: p.label for p in load_prompts("v3").entries}
        self.doc = {"categories": [{"id": key, "name": name} for key, name in self.categories.items()],
                    "images": [{"id": 41, "width": 80, "height": 20}],
                    "annotations": [{"id": 7, "image_id": 41, "category_id": 0, "iscrowd": 0,
                                     "area": 60, "bbox": [1, 2, 10, 6]}]}
        self.gt.write_text(json.dumps(self.doc))
        self.summary = {"partition": "val", "is_mock": False, "detector": "fixture",
                        "items": [{"image_id": 41, "json": "result.json"}]}
        self.output = {"image_id": 41, "image_width": 80, "image_height": 20, "is_mock": False,
                       "detector": "fixture", "detections": [{"class_id": 0, "label": "person",
                           "detection_id": "synthetic_test_case", "confidence": .9, "bbox_xyxy": [1, 2, 11, 8]}]}

    def write_run(self):
        (self.root / "summary.json").write_text(json.dumps(self.summary))
        (self.root / "result.json").write_text(json.dumps(self.output))

    def test_ap_fixture_and_missing_class_na(self):
        self.write_run()
        metrics = evaluate(self.gt, self.root, "bbox")
        self.assertAlmostEqual(metrics["AP50_95"], 1)
        self.assertIsNone(metrics["per_class"]["no_vest"])

    def test_empty_predictions_ap_zero_only_with_gt(self):
        self.output["detections"] = []
        self.write_run()
        metrics = evaluate(self.gt, self.root, "bbox")
        self.assertEqual(metrics["per_class"]["person"]["AP50"], 0)
        self.assertIsNone(metrics["per_class"]["no_mask"])

    def test_incomplete_split_and_mock(self):
        self.summary["items"] = []
        self.write_run()
        with self.assertRaisesRegex(ValueError, "Incomplete run"):
            evaluate(self.gt, self.root, "bbox")
        self.summary["is_mock"] = True
        self.write_run()
        with self.assertRaisesRegex(ValueError, "non-mock"):
            evaluate(self.gt, self.root, "bbox")

    def test_mask_ap_with_fixture(self):
        from pycocotools.mask import encode
        import numpy as np

        mask = np.zeros((20, 80), dtype=np.uint8, order="F")
        mask[2:8, 1:11] = 1
        rle = encode(mask)
        rle["counts"] = rle["counts"].decode("ascii")
        self.doc["annotations"][0]["segmentation"] = rle
        self.gt.write_text(json.dumps(self.doc))
        self.summary["segmenter_config"] = {"name": "test_fixture"}
        self.output["masks"] = [{"detection_id": "synthetic_test_case", "class_id": 0,
                                 "segmentation": rle}]
        self.write_run()
        metrics = evaluate(self.gt, self.root, "segm")
        self.assertAlmostEqual(metrics["AP50_95"], 1)
        self.assertNotIn("no_vest", metrics["per_class"])

    def test_exclude_cohort_image_marked_quarantine(self):
        self.doc["images"].append({"id": 42, "width": 20, "height": 40, "status": "quarantine"})
        self.doc["annotations"].append({"id": 8, "image_id": 42, "category_id": 4, "iscrowd": 0,
                                        "area": 60, "bbox": [1, 2, 10, 6]})
        self.gt.write_text(json.dumps(self.doc))
        self.write_run()
        metrics = evaluate(self.gt, self.root, "bbox")
        self.assertEqual(metrics["evaluated_image_count"], 1)
        self.assertIsNone(metrics["per_class"]["no_vest"])

    def test_reject_invalid_annotations_and_missing_masks(self):
        with self.assertRaisesRegex(ValueError, "Missing ground-truth mask"):
            validate_gt(self.doc, "segm", self.categories)
        self.doc["annotations"][0]["bbox"][0] = -2
        with self.assertRaisesRegex(ValueError, "Invalid COCO box"):
            validate_gt(self.doc, "bbox", self.categories)


if __name__ == "__main__":
    unittest.main()
