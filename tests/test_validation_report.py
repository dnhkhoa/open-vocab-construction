import unittest

from src.prompt_ablation import prompt_texts
from src.validation_report import evaluation_views


class ValidationReportTests(unittest.TestCase):
    def test_source_views_keep_image_id_coverage_and_drop_unsupported_labels(self):
        doc = {
            "images": [{"id": 10, "source": "css"}, {"id": 12, "source": "pictor"}],
            "categories": [{"id": 0, "name": "person"}, {"id": 4, "name": "no_vest"}],
            "annotations": [
                {"image_id": 10, "category_id": 4},
                {"image_id": 12, "category_id": 0},
                {"image_id": 12, "category_id": 4},
            ],
        }
        summary = {"items": [{"image_id": 10}, {"image_id": 12}]}
        config = {"sources": {"css": {"mapping": {"Person": "person", "NO-Vest": "no_vest"}},
                              "pictor": {"mapping": {"worker": "person"}}}}
        views = {name: (view, run, scope) for name, view, run, scope in
                 evaluation_views(doc, summary, config, {0: "person", 4: "no_vest"})}
        pic, run, scope = views["pictor"]
        self.assertEqual([row["id"] for row in pic["images"]], [12])
        self.assertEqual([row["image_id"] for row in run["items"]], [12])
        self.assertEqual([row["category_id"] for row in pic["annotations"]], [0])
        self.assertEqual(scope, {"person"})
        self.assertEqual(len(views["all_sources"][0]["annotations"]), 3)
        self.assertEqual(len(doc["annotations"]), 3)


    def test_single_class_ablation_is_allowed_only_for_independent_grounding_dino(self):
        left = {"detector": "grounding_dino", "detector_config": {"prompt_mode": "one_phrase_per_forward"},
                "prompt_entries": [{"class_id": 4, "text": "human upper body without a safety vest"}]}
        right = {"prompt_entries": [{"class_id": 0, "text": "person"},
                                    {"class_id": 4, "text": "upper torso without a reflective safety vest"}]}
        self.assertEqual(prompt_texts(left, right)[0], "human upper body without a safety vest")
        with self.assertRaisesRegex(ValueError, "vocabularies differ"):
            prompt_texts({**left, "detector": "yolo_world"}, right)
