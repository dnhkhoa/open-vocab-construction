from pathlib import Path
import unittest

from src.build_dataset import SourceImage, dedup_groups, prepare_candidate, validate_box


def image(name, split, sha, phash, source="css", old_id=None, annotation=True):
    path = Path(name)
    return SourceImage(source, split, path, Path("a.txt") if annotation else None,
                       [], sha, 640, 640, phash, record_id=name, old_id=old_id)


class DatasetBuildTests(unittest.TestCase):
    def test_small_rounding_is_clipped_but_real_invalid_is_rejected(self):
        self.assertEqual(validate_box((-0.1, 5, 10, 15), 640, 640), (0, 5, 10, 10))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            validate_box((-40, 5, 10, 15), 640, 640)

    def test_css_variants_cannot_leak_across_splits(self):
        train = image("base_jpg.rf.1.jpg", "train", "sha1", 0)
        test = image("base_jpg.rf.2.jpg", "test", "sha2", 2**128 - 1)
        prepare_candidate(dedup_groups([train, test]))
        self.assertEqual(test.candidate_split, "test")
        self.assertIsNone(train.candidate_split)
        self.assertEqual(train.group_id, test.group_id)

    def test_near_original_reference_never_enters_new_training(self):
        new = image("input.jpg", "train", "sha1", 3)
        old = image("original.jpg", "val", "sha2", 1, source="construction_ppe", old_id=15, annotation=False)
        prepare_candidate(dedup_groups([new, old]))
        self.assertIsNone(new.candidate_split)
        self.assertEqual(new.exclusion, "near_or_exact_duplicate_of_historical_val")

    def test_matching_historical_id_retained_in_validation(self):
        seen = image("restored.jpg", "val", "sha1", 3, old_id=15)
        peer = image("variant.jpg", "train", "sha1", 3)
        prepare_candidate(dedup_groups([seen, peer]))
        self.assertEqual(seen.candidate_split, "val")
        self.assertIsNone(peer.candidate_split)
        self.assertEqual(seen.old_id, 15)

    def test_missing_annotation_is_quarantined(self):
        frame = image("frame.jpg", "unassigned", "sha1", 3, annotation=False)
        frame.errors.append("missing_source_annotation")
        prepare_candidate(dedup_groups([frame]))
        self.assertIsNone(frame.candidate_split)
        self.assertEqual(frame.exclusion, "source_annotation_review")


if __name__ == "__main__":
    unittest.main()
