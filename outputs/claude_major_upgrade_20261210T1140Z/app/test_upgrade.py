"""CPU tests for the upgrade adapter, person-state rules and the "Phân tích kỹ" app profile.
Run from the project root:
  CUDA_VISIBLE_DEVICES='' .venv-runtime/bin/python -m unittest discover -s outputs/claude_major_upgrade_20261210T1140Z/app -p 'test_upgrade.py' -v
"""
import io
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))

from PIL import Image  # noqa: E402

from src.contracts import DetectionRecord, build_result  # noqa: E402
import ovd_upgrade as up  # noqa: E402
import upgrade_app as app  # noqa: E402


def det(i, label, score, box):
    cid = {"person": 0, "hardhat": 1, "no_hardhat": 2, "vest": 3, "no_vest": 4}[label]
    return DetectionRecord(f"x:{i}", cid, label, score, tuple(map(float, box)))


class PersonStateRules(unittest.TestCase):
    def state(self, dets, ppe, idx=0):
        return up.person_ppe_states(dets)[idx][ppe]["state"]

    def test_has_ppe_from_positive_box(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "hardhat", .8, (130, 100, 170, 140))]
        self.assertEqual(self.state(d, "hardhat"), "has_ppe")

    def test_missing_candidate_needs_visible_region(self):
        d = [det(0, "person", .9, (100, 100, 200, 400))]
        self.assertEqual(self.state(d, "hardhat"), "missing_candidate")
        self.assertEqual(self.state(d, "vest"), "missing_candidate")

    def test_small_person_is_insufficient(self):
        d = [det(0, "person", .9, (100, 100, 110, 130))]
        self.assertEqual(self.state(d, "vest"), "insufficient_evidence")

    def test_weak_score_is_insufficient(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "vest", .25, (115, 160, 185, 300))]
        self.assertEqual(self.state(d, "vest"), "insufficient_evidence")

    def test_negation_box_never_sets_state(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "vest", .7, (115, 160, 185, 300)),
             det(2, "no_vest", .9, (115, 160, 185, 300))]
        self.assertEqual(self.state(d, "vest"), "has_ppe")

    def test_occluded_back_person_is_insufficient(self):
        back = det(0, "person", .9, (100, 100, 200, 300))
        front = det(1, "person", .8, (90, 120, 210, 420))   # lower bottom edge = closer to camera
        states = {p["person_id"]: p["vest"]["state"] for p in up.person_ppe_states([back, front])}
        self.assertEqual(states["x:0"], "insufficient_evidence")

    def test_box_shared_by_two_people_goes_to_review(self):
        a = det(0, "person", .9, (100, 100, 200, 400)); b = det(1, "person", .85, (150, 100, 250, 400))
        helmet = det(2, "hardhat", .8, (160, 102, 190, 138))   # inside both head bands
        states = up.person_ppe_states([a, b, helmet])
        self.assertEqual({p["hardhat"]["state"] for p in states}, {"insufficient_evidence"})
        self.assertTrue(all("shared" in p["hardhat"]["reason"] for p in states))

    def test_priority_ranks_but_never_sets_state(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "no_hardhat", .6, (130, 100, 170, 140))]
        h = up.person_ppe_states(d)[0]["hardhat"]
        self.assertEqual((h["state"], h["priority"]), ("missing_candidate", "high"))
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "hardhat", .8, (130, 100, 170, 140)),
             det(2, "no_hardhat", .9, (130, 100, 170, 140))]
        h = up.person_ppe_states(d)[0]["hardhat"]
        self.assertEqual((h["state"], h["priority"]), ("has_ppe", None))
        h = up.person_ppe_states(d[:1])[0]["hardhat"]
        self.assertEqual(h["priority"], "normal")

    def test_duplicate_person_boxes_are_merged(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "person", .6, (102, 101, 201, 398))]
        self.assertEqual(len(up.person_ppe_states(d)), 1)

    def test_geometry_came_from_train(self):
        g = json.loads((HERE / "person_geometry.json").read_text(encoding="utf-8"))
        self.assertIn("TRAIN", g["source"])
        self.assertGreater(g["head"]["n_train"], 1000)


class ConfigPinning(unittest.TestCase):
    def test_revisions_are_full_shas(self):
        for spec in up.CONFIG["detectors"].values():
            if spec.get("local_dir"):   # fine-tuned weights: pinned by file hash, base by full revision
                self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(spec["base_revision"], r"^[0-9a-f]{40}$")
            else:
                self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(up.CONFIG["vest_crop"]["sha256"], r"^[0-9a-f]{64}$")

    def test_profile_registered_without_dropping_defaults(self):
        for p in ("adaptive", "multiscale", "dino", "llmdet_person", "llmdet_ft_person"):
            self.assertIn(p, app.base.PROFILES)

    def test_wrong_checkpoint_hash_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "model.safetensors").write_bytes(b"not the pinned weights")
            spec = {**up.CONFIG["detectors"]["llmdet_base_ft"], "local_dir": d}
            up.CONFIG["detectors"]["_tmp"] = spec
            try:
                with self.assertRaises(ValueError):
                    up.HFGroundedDetector("cpu", "_tmp")
            finally:
                del up.CONFIG["detectors"]["_tmp"]


class StubVestCheck(up.VestCropCheck):
    """VestCropCheck rules with fixed crop probabilities (no CLIP)."""
    def __init__(self, probs):
        self.head = {"hi": .68, "lo": .38}; self.probs = probs
        self.metadata = {"rule": "V3", "stub": True}

    def probabilities(self, image, states):
        return self.probs


class VestCropRules(unittest.TestCase):
    img = Image.new("RGB", (400, 500))

    def vest_state(self, dets, p):
        states = up.person_ppe_states(dets)
        StubVestCheck([p] * len(states)).apply(self.img, states)
        return states[0]["vest"]

    def test_crop_vest_cancels_missing(self):
        d = [det(0, "person", .9, (100, 100, 200, 400))]
        self.assertEqual(self.vest_state(d, .9)["state"], "has_ppe")

    def test_unsure_crop_keeps_missing_candidate(self):
        d = [det(0, "person", .9, (100, 100, 200, 400))]
        self.assertEqual(self.vest_state(d, .5)["state"], "missing_candidate")

    def test_crop_resolves_weak_score(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "vest", .25, (115, 160, 185, 300))]
        self.assertEqual(self.vest_state(d, .1)["state"], "missing_candidate")
        self.assertEqual(self.vest_state(d, .9)["state"], "has_ppe")
        self.assertEqual(self.vest_state(d, .5)["state"], "insufficient_evidence")

    def test_conflict_goes_to_review_not_alert(self):
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "vest", .4, (115, 160, 185, 300))]
        self.assertEqual(self.vest_state(d, .1)["state"], "insufficient_evidence")
        d = [det(0, "person", .9, (100, 100, 200, 400)), det(1, "vest", .8, (115, 160, 185, 300))]
        self.assertEqual(self.vest_state(d, .1)["state"], "has_ppe")   # strong detector vest wins

    def test_small_person_never_flagged_by_crop(self):
        d = [det(0, "person", .9, (100, 100, 110, 130))]
        self.assertEqual(self.vest_state(d, .01)["state"], "insufficient_evidence")

    def test_shared_box_stays_in_review(self):
        a = det(0, "person", .9, (100, 100, 200, 400)); b = det(1, "person", .85, (150, 100, 250, 400))
        vest = det(2, "vest", .8, (160, 170, 190, 300))
        states = up.person_ppe_states([a, b, vest])
        StubVestCheck([.01, .01]).apply(self.img, states)
        self.assertEqual({p["vest"]["state"] for p in states}, {"insufficient_evidence"})


class FakeDetector:
    name = "fake"
    metadata = {"precision": "fp16", "repo": "fake", "revision": "0" * 40}

    def __init__(self, empty=False):
        self.empty = empty

    def predict(self, sample, image, prompts):
        entries = {p.label: p for p in prompts.entries}
        rows = [] if self.empty else [
            (entries["person"], .9, (10, 10, 60, 160), "person"),
            (entries["vest"], .7, (16, 40, 54, 110), "vest"),
            (entries["no_hardhat"], .5, (20, 10, 45, 35), "no_hardhat"),
            (entries["gloves"], .22, (5, 5, 9, 9), "gloves")]          # below display, above floor
        return build_result(sample, self.name, rows)


class AppProfile(unittest.TestCase):
    def run_profile(self, empty=False, profile="llmdet_person"):
        analyzer = app.UpgradeAnalyzer("cpu", make_detector=lambda device, profile: FakeDetector(empty))
        analyzer.vest_check = StubVestCheck([.2])
        buf = io.BytesIO(); Image.new("RGB", (80, 200), "gray").save(buf, format="PNG")
        return analyzer.process(buf.getvalue(), profile, False)

    def test_ft_profile_runs_vest_check(self):
        pred = self.run_profile(profile="llmdet_ft_person")["prediction"]
        self.assertEqual(pred["vest_crop_check"]["rule"], "V3")
        self.assertEqual(pred["person_ppe_states"][0]["vest"]["crop_p_vest"], .2)
        self.assertEqual(pred["person_ppe_states"][0]["vest"]["state"], "has_ppe")   # vest box .7 >= .5 wins

    def test_base_profile_has_no_vest_check(self):
        self.assertIsNone(self.run_profile()["prediction"]["vest_crop_check"])

    def test_json_contract(self):
        out = self.run_profile()
        pred = out["prediction"]
        self.assertEqual(pred["display_cutoff"], .35)
        self.assertTrue(all(d["confidence"] >= .35 for d in pred["detections"]))
        self.assertEqual(len(pred["person_ppe_states"]), 1)
        p = pred["person_ppe_states"][0]
        self.assertEqual(p["vest"]["state"], "has_ppe")
        self.assertEqual(p["hardhat"]["state"], "missing_candidate")
        no_ids = [d["detection_id"] for d in pred["detections"] if d["label"].startswith("no_")]
        self.assertTrue(set(no_ids) <= set(pred["review_candidate_ids"]))
        self.assertIn(p["person_id"], pred["review_candidate_ids"])
        Image.open(io.BytesIO(__import__("base64").b64decode(out["preview_jpeg_base64"]))).verify()
        json.dumps(out, allow_nan=False)

    def test_empty_image(self):
        pred = self.run_profile(empty=True)["prediction"]
        self.assertEqual(len(pred["detections"]), 0)  # tuple in-process, [] in JSON
        self.assertEqual(pred["person_ppe_states"], [])
        self.assertEqual(pred["review_candidate_ids"], [])


if __name__ == "__main__":
    unittest.main()
