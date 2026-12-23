import unittest

import numpy as np
from pycocotools import mask as mask_utils

from src.mask_box_comparison import instance_rle, match_boxes


class MaskBoxComparisonTests(unittest.TestCase):
    def test_same_class_box_matched_one_to_one(self):
        gt = [{"class_id": 1, "bbox_xyxy": (1, 1, 6, 6)},
              {"class_id": 1, "bbox_xyxy": (1, 1, 6, 6)},
              {"class_id": 3, "bbox_xyxy": (1, 1, 6, 6)}]
        pred = [{"class_id": 1, "bbox_xyxy": (1, 1, 6, 6)}]
        self.assertEqual(match_boxes(gt, pred), {0: (0, 1.0)})

    def test_rle_preserves_original_size_and_area(self):
        bitmap = np.zeros((9, 15), dtype=np.uint8, order="F")
        bitmap[2:8, 3:9] = 1
        data = mask_utils.encode(bitmap)
        data["counts"] = data["counts"].decode("ascii")
        encoded = instance_rle(data, 9, 15)
        self.assertEqual(mask_utils.area(encoded), 36)
        with self.assertRaisesRegex(ValueError, "Mask size differs"):
            instance_rle(data, 15, 9)
