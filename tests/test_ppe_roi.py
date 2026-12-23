"""Person crop geometry and preservation of the inference contract."""
from pathlib import Path
import unittest

from PIL import Image

from src.config import load_prompts
from src.contracts import ImageSample, build_result
from src.ppe_adaptive import second_pass_reason
from src.ppe_roi import Candidate, PersonCropYoloWorld, merge_views, person_views, restore_candidate
from src.ppe_roi_run import DisplayFilter


class StubDetector:
    name = "MOCK_PPE_BACKEND"

    def __init__(self, by_view):
        self.by_view = by_view
        self.calls = []

    def predict(self, sample, image, prompts):
        self.calls.append((sample.record_id, image.size))
        assert image.size == (sample.width, sample.height)
        key = sample.record_id.split(":")[-1]
        prompts = {prompt.label: prompt for prompt in prompts.entries}
        return build_result(sample, self.name, ((prompts[label], score, bbox, label)
                            for label, score, bbox in self.by_view.get(key, ())))


class PersonCropTest(unittest.TestCase):
    def setUp(self):
        self.sample = ImageSample(11, "frame", Path("mock"), 300, 160)
        self.image = Image.new("RGB", (300, 160))
        self.prompts = load_prompts("v3")

    def test_crop_is_bounded_and_uses_parent_pixels_on_a_non_square_image(self):
        whole, torso = person_views((240, 1, 300, 151), 300, 160, torso=True)
        self.assertEqual(whole.bounds, (234, 0, 300, 160))
        self.assertEqual(torso.bounds, (234, 19, 300, 94))
        detector = StubDetector({"frame": [("vest", .6, (9, 10, 25, 40))]})
        local = detector.predict(self.sample, self.image, self.prompts).detections[0]
        self.assertEqual(restore_candidate(local, whole, "crop").box, (243., 10., 259., 40.))

    def test_missing_or_tiny_person_uses_full_frame_and_never_infers_absence(self):
        for people in ((), (("person", .9, (1, 2, 37, 100)),), (("person", .24, (1, 2, 90, 140)),)):
            with self.subTest(people=people):
                backend = StubDetector({"frame": people})
                detector = PersonCropYoloWorld(backend, torso=True)
                result = detector.predict(self.sample, self.image, self.prompts)
                self.assertEqual(len(backend.calls), 1)
                self.assertEqual(detector.last_trace["crops"], [])
                self.assertFalse(any(d.label.startswith("no_") for d in result.detections))

    def test_positive_crop_does_not_promote_no_vest_and_torso_requires_a_model_box(self):
        by_view = {"frame": [("person", .9, (40, 10, 140, 150))],
                   "crop_1": [("vest", .8, (25, 26, 80, 75)), ("no_vest", .9, (25, 26, 80, 75))],
                   "crop_2": [("no_vest", .7, (28, 12, 89, 59)), ("hardhat", .8, (40, 40, 50, 60))]}
        plain = PersonCropYoloWorld(StubDetector(by_view))
        torso = PersonCropYoloWorld(StubDetector(by_view), torso=True)
        self.assertEqual({d.label for d in plain.predict(self.sample, self.image, self.prompts).detections},
                         {"person", "vest"})
        result = torso.predict(self.sample, self.image, self.prompts)
        no_vest = next(d for d in result.detections if d.label == "no_vest")
        self.assertEqual(no_vest.bbox_xyxy, (58., 38., 119., 85.))
        self.assertEqual(no_vest.confidence, .7)
        self.assertEqual(torso.last_trace["view_by_detection"][no_vest.detection_id], "crop_2")
        self.assertEqual(result.image_id, self.sample.image_id)
        self.assertNotIn("hardhat", {d.label for d in result.detections})

    def test_cross_view_dedup_uses_class_and_retains_original_confidence(self):
        backend = StubDetector({"frame": [("vest", .5, (20, 20, 80, 80)),
                                          ("no_vest", .6, (20, 20, 80, 80)),
                                          ("vest", .7, (20, 20, 80, 80))]})
        low, other, high = backend.predict(self.sample, self.image, self.prompts).detections
        candidates = [Candidate(low, low.bbox_xyxy, "full"), Candidate(other, other.bbox_xyxy, "full"),
                      Candidate(high, high.bbox_xyxy, "crop")]
        self.assertEqual([item.detection.confidence for item in merge_views(candidates)], [.7, .6])
        equal = Candidate(low, low.bbox_xyxy, "crop")
        self.assertEqual(merge_views((candidates[0], equal))[0].view, "full")

    def test_adaptive_pass_uses_person_confidence_and_resized_height(self):
        self.assertEqual(second_pass_reason((), 1280, 720), "no_confident_person")
        frame = ImageSample(12, "frame", Path("mock"), 1280, 720)
        image = Image.new("RGB", (1280,720))
        small = StubDetector({"frame": [("person", .7, (10, 20, 100, 220))]})
        large = StubDetector({"frame": [("person", .7, (10, 20, 100, 340))]})
        weak = StubDetector({"frame": [("person", .2, (10, 20, 100, 420))]})
        detect = lambda fake: fake.predict(frame, image, self.prompts).detections
        self.assertEqual(second_pass_reason(detect(small), 1280, 720), "small_person_candidate")
        self.assertEqual(second_pass_reason(detect(weak), 1280, 720), "no_confident_person")
        self.assertIsNone(second_pass_reason(detect(large), 1280, 720))
        self.assertEqual(second_pass_reason(detect(large) + detect(small), 1280, 720),
                         "small_person_candidate")

    def test_crops_use_bounded_work_and_display_filter_preserves_ids(self):
        people = [("person", .9 - i/20, (i*20, 0, i*20+42, 135)) for i in range(9)]
        people.append(("hardhat", .1, (50, 30, 70, 50)))
        backend = StubDetector({"frame": people})
        detector = PersonCropYoloWorld(backend, torso=True)
        result = detector.predict(self.sample, self.image, self.prompts)
        self.assertEqual(detector.last_trace["people"], 6)
        self.assertEqual(len(detector.last_trace["crops"]), 12)
        shown = DisplayFilter(detector).predict(self.sample, self.image, self.prompts)
        self.assertEqual(tuple(d.detection_id for d in shown.detections),
                         tuple(d.detection_id for d in result.detections if d.confidence >= .25))


if __name__ == "__main__":
    unittest.main()
