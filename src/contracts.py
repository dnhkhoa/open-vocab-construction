"""Data contract v1. All boxes are continuous XYXY edges in original RGB pixels."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class ImageSample:
    image_id: int | str
    record_id: str
    path: Path
    width: int
    height: int


@dataclass(frozen=True)
class Prompt:
    class_id: int
    label: str
    text: str
    segmentation_eligible: bool


@dataclass(frozen=True)
class PromptSet:
    version: str
    entries: tuple[Prompt, ...]


@dataclass(frozen=True)
class DetectionRecord:
    detection_id: str
    class_id: int
    label: str
    confidence: float
    bbox_xyxy: Box
    raw_phrase: str | None = None


@dataclass(frozen=True)
class DetectionResult:
    image_id: int | str
    image_width: int
    image_height: int
    detector_name: str
    detections: tuple[DetectionRecord, ...]


@dataclass(frozen=True)
class BoxPrompt:
    detection_id: str
    class_id: int
    bbox_xyxy: Box


@dataclass(frozen=True)
class MaskResult:
    detection_id: str
    class_id: int
    segmentation: dict
    model_score: float


def clip_box(box, width: int, height: int) -> Box | None:
    x1, y1, x2, y2 = map(float, box)
    if not all(map(isfinite, (x1, y1, x2, y2))):
        raise ValueError("Box coordinates must be finite")
    x1, x2 = min(width, max(0, x1)), min(width, max(0, x2))
    y1, y2 = min(height, max(0, y1)), min(height, max(0, y2))
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def normalized_cxcywh_to_xyxy(box, width: int, height: int) -> Box | None:
    cx, cy, w, h = box
    return clip_box(((cx - w / 2) * width, (cy - h / 2) * height,
                     (cx + w / 2) * width, (cy + h / 2) * height), width, height)


def coco_xywh_to_xyxy(box, width: int, height: int) -> Box | None:
    x, y, w, h = box
    return clip_box((x, y, x + w, y + h), width, height)


def undo_letterbox(box, scale, left, top, width: int, height: int) -> Box | None:
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Letterbox scale must be positive and finite")
    x1, y1, x2, y2 = box
    return clip_box(((x1 - left) / scale, (y1 - top) / scale,
                     (x2 - left) / scale, (y2 - top) / scale), width, height)


def build_result(sample, name, rows):
    detections = []
    for prompt, score, coordinates, phrase in rows:
        score = float(score)
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{name}: invalid confidence")
        box = clip_box(coordinates, sample.width, sample.height)
        if box is not None:
            detection_id = f"{sample.record_id}:{name}:{len(detections):04d}"
            detections.append(DetectionRecord(detection_id, prompt.class_id, prompt.label,
                                              score, box, phrase))
    return DetectionResult(sample.image_id, sample.width, sample.height, name, tuple(detections))
