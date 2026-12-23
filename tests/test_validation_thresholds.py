import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.config import load_prompts
from src.validation_thresholds import sweep
from src.yolo_scale_fusion import fuse
from src.yoloworld_validation_variant import build_prompts


class ThresholdDevelopmentTests(unittest.TestCase):
    def test_frozen_test_predictions_cannot_enter_development_sweep(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            gt = root / "gt.json"
            gt.write_text("{}")
            (root / "summary.json").write_text('{"partition":"test","is_mock":false}')
            with self.assertRaisesRegex(ValueError, "only real validation"):
                sweep(gt, root, [.05])

    def test_lower_score_box_is_only_counted_at_lower_operating_point(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prompts = load_prompts("v3").entries
            gt = root / "gt.json"
            gt.write_text(json.dumps({
                "categories": [{"id": p.class_id, "name": p.label} for p in prompts],
                "images": [{"id": 1, "width": 80, "height": 20}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 4,
                                 "bbox": [1,2,10,6], "area": 60, "iscrowd": 0}],
            }))
            (root/"summary.json").write_text(json.dumps({
                "partition": "val", "prompts": "v3", "is_mock": False, "detector": "fixture",
                "detector_config": {"confidence": .02},
                "prompt_entries": [{"class_id": p.class_id} for p in prompts],
                "items": [{"image_id": 1, "json": "pred.json"}],
            }))
            (root/"pred.json").write_text(json.dumps({
                "image_id": 1, "image_width": 80, "image_height": 20, "detector": "fixture",
                "is_mock": False, "detections": [{"detection_id": "p", "label": "no_vest",
                          "class_id": 4, "bbox_xyxy": [1,2,11,8], "confidence": .08}],
            }))
            result = sweep(gt,root,[.25,.05])
            self.assertEqual(result["sweep"]["0.250"]["recall_iou50"],0)
            self.assertAlmostEqual(result["sweep"]["0.050"]["AP50"],1.0)
            self.assertAlmostEqual(result["sweep"]["0.050"]["recall_iou50"],1.0)
            with self.assertRaisesRegex(ValueError, "below the original inference floor"):
                sweep(gt,root,[.01])

    def test_prompt_override_preserves_taxonomy(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"prompts.json"
            path.write_text('{"hardhat":"hard hat"}')
            variant = build_prompts(path).entries
            baseline = load_prompts("v3").entries
            self.assertEqual([(row.class_id,row.label) for row in variant],
                             [(row.class_id,row.label) for row in baseline])
            self.assertEqual(next(r.text for r in variant if r.label=="hardhat"),"hard hat")
            path.write_text('{"invented_class":"unexpected"}')
            with self.assertRaisesRegex(ValueError,"preserve every baseline class"):
                build_prompts(path)


    def test_fusion_suppresses_same_class_duplicates_only_within_an_image(self):
        a={"image_id":1,"category_id":4,"bbox":[0,0,10,10],"score":.9}
        candidates=[{**a,"score":.5},{**a,"category_id":3},{**a,"image_id":2},a]
        fused=fuse(candidates)
        self.assertEqual(len(fused),3)
        self.assertNotIn(candidates[0],fused)
        self.assertIn(candidates[1],fused)
        self.assertIn(candidates[2],fused)
