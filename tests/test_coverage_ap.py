import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.config import load_prompts
from src.coverage_ap import measure
from src.evaluate import evaluate
from src.validation_report import make_report


class CoverageApTests(unittest.TestCase):
    def test_missing_source_class_masks_only_unsupported_images(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            images = [
                {"id": 1, "source": "css", "width": 80, "height": 20},
                {"id": 2, "source": "css", "width": 80, "height": 20},
                {"id": 3, "source": "other", "width": 80, "height": 20},
            ]
            gt = folder / "gt.json"
            gt.write_text(json.dumps({
                "categories": [{"id": p.class_id, "name": p.label} for p in load_prompts("v3").entries],
                "images": images,
                "annotations": [{"id": 1, "image_id": 1, "category_id": 4,
                                 "bbox": [1, 2, 10, 6], "area": 60, "iscrowd": 0}],
            }))
            items = []
            for key, score in [(1, .8), (2, .9), (3, .99)]:
                filename = f"{key}.json"
                items.append({"image_id": key, "json": filename, "latency_seconds": .1})
                (folder / filename).write_text(json.dumps({
                    "image_id": key, "image_width": 80, "image_height": 20, "is_mock": False,
                    "detector": "fixture", "detections": [{"detection_id": str(key), "class_id": 4,
                        "label": "no_vest", "confidence": score, "bbox_xyxy": [1, 2, 11, 8]}],
                }))
            (folder / "summary.json").write_text(json.dumps({
                "partition": "test", "is_mock": False, "detector": "fixture", "prompts": "v3",
                "detector_config": {}, "items": items, "segmenter_config": None,
            }))
            config = {"review_status": "synthetic_fixture_only",
                      "sources": {"css": {"mapping": {"NO-vest": "no_vest"}},
                                  "other": {"mapping": {"person": "person"}}}}
            result = measure(gt, folder, config, "test")
            self.assertEqual(result["supported_classes"], 1)
            self.assertAlmostEqual(result["AP50"], .5)
            self.assertAlmostEqual(evaluate(gt, folder, "bbox")["AP50"], 1 / 3)
            stat = next(row for row in result["per_class"] if row["label"] == "no_vest")
            self.assertEqual(stat["eligible_images"], 2)
            self.assertEqual(stat["predictions_outside_scope"], 1)
            self.assertIsNone(next(r for r in result["per_class"] if r["label"] == "person")["AP50"])
            with self.assertRaisesRegex(ValueError, "standard real-model val"):
                make_report(gt, folder, config)
