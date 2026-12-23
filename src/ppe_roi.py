"""Image-only PPE refinement using model-predicted person regions."""
from dataclasses import dataclass
from math import ceil, floor

from .compare_prompts import iou
from .contracts import Box, DetectionRecord, ImageSample, build_result


PPE_LABELS = frozenset({"hardhat", "vest", "mask", "gloves", "boots", "goggles"})
PERSON_SCORE = .25
MIN_PERSON_WIDTH = 40
MIN_PERSON_HEIGHT = 96
MAX_PEOPLE = 6
FUSION_IOU = .55
MAX_BOXES = 300


@dataclass(frozen=True)
class View:
    bounds: tuple[int, int, int, int]
    region: Box
    labels: frozenset[str]


@dataclass(frozen=True)
class Candidate:
    detection: DetectionRecord
    box: Box
    view: str


def person_views(box, width, height, torso=False):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < MIN_PERSON_WIDTH or h < MIN_PERSON_HEIGHT:
        return ()
    left, right = max(0, floor(x1-.1*w)), min(width, ceil(x2+.1*w))
    full = View((left, max(0, floor(y1-.1*h)), right, min(height, ceil(y2+.1*h))), box, PPE_LABELS)
    if not torso:
        return (full,)
    top, bottom = y1+.12*h, y1+.62*h
    upper = View((left, floor(top), right, ceil(bottom)), (x1, top, x2, bottom), frozenset({"no_vest"}))
    return full, upper


def restore_candidate(detection, view, name):
    if detection.label not in view.labels:
        return None
    left, top, _, _ = view.bounds
    x1, y1, x2, y2 = detection.bbox_xyxy
    box = (x1+left, y1+top, x2+left, y2+top)
    rx1, ry1, rx2, ry2 = view.region
    if not (rx1 <= (box[0]+box[2])/2 < rx2 and ry1 <= (box[1]+box[3])/2 < ry2):
        return None
    return Candidate(detection, box, name)


def merge_views(candidates):
    """Suppress duplicates across views, giving the full frame priority on a score tie."""
    kept = []
    by_class = {}
    for item in sorted(candidates, key=lambda c: -c.detection.confidence):
        prior = by_class.setdefault(item.detection.class_id, [])
        if any(other.view != item.view and iou(other.box, item.box) >= FUSION_IOU for other in prior):
            continue
        prior.append(item)
        kept.append(item)
        if len(kept) == MAX_BOXES:
            break
    return kept


class PersonCropYoloWorld:
    def __init__(self, backend, *, torso=False):
        self.backend = backend
        self.torso = torso
        self.name = "yolo_world_person_ppe_torso" if torso else "yolo_world_person_ppe"
        self.metadata = {
            **getattr(backend, "metadata", {}), "ppe_labels": sorted(PPE_LABELS),
            "person_score": PERSON_SCORE, "min_person_pixels": [MIN_PERSON_WIDTH, MIN_PERSON_HEIGHT],
            "max_people": MAX_PEOPLE, "person_padding": .1, "torso_fraction": [.12, .62] if torso else None,
            "cross_view_iou": FUSION_IOU, "no_ppe_policy": "explicit_candidates_for_review",
        }
        self.last_trace = None

    def predict(self, sample, image, prompts):
        self.last_trace = None
        base = self.backend.predict(sample, image, prompts)
        candidates = [Candidate(d, d.bbox_xyxy, "full") for d in base.detections]
        people = sorted((d for d in base.detections
                         if d.label == "person" and d.confidence >= PERSON_SCORE),
                        key=lambda d: -d.confidence)
        views = []
        num_people = 0
        for person in people:
            eligible = person_views(person.bbox_xyxy, sample.width, sample.height, self.torso)
            if not eligible:
                continue
            views.extend((person.detection_id, view) for view in eligible)
            num_people += 1
            if num_people == MAX_PEOPLE:
                break
        crops = []
        for index, (parent_id, view) in enumerate(views):
            name = f"crop_{index+1}"
            crop = image.crop(view.bounds)
            record = f"{sample.record_id}:{name}"
            child = ImageSample(sample.image_id, record, sample.path, *crop.size)
            local = self.backend.predict(child, crop, prompts)
            if (local.image_id, local.image_width, local.image_height) != (child.image_id, *crop.size):
                raise ValueError("Crop predictor returned inconsistent image dimensions or ID")
            crops.append({"view": name, "full_frame_person_detection_id": parent_id,
                          "bounds_xyxy": view.bounds, "region_xyxy": view.region, "labels": sorted(view.labels)})
            for detection in local.detections:
                item = restore_candidate(detection, view, name)
                if item is not None:
                    candidates.append(item)
        entries = {p.class_id: p for p in prompts.entries}
        kept = merge_views(candidates)
        rows = ((entries[c.detection.class_id], c.detection.confidence, c.box, c.detection.raw_phrase)
                for c in kept)
        result = build_result(sample, self.name, rows)
        if len(result.detections) != len(kept):
            raise ValueError("Crop mapping produced a degenerate detection")
        self.last_trace = {
            "people": num_people, "crops": crops,
            "view_by_detection": {d.detection_id: c.view for d, c in zip(result.detections, kept, strict=True)},
        }
        return result
