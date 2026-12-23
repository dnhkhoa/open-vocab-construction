"""Detector -> original-pixel box prompts -> optional segmenter."""
from math import isfinite
from typing import Protocol

from .contracts import BoxPrompt, DetectionResult, ImageSample, MaskResult, PromptSet, build_result, clip_box
from .dataset import read_image


class Detector(Protocol):
    name: str

    def predict(self, sample: ImageSample, image, prompts: PromptSet) -> DetectionResult: ...


class ImageSegmenter(Protocol):
    name: str

    def predict(self, sample: ImageSample, image, boxes: tuple[BoxPrompt, ...]) -> tuple[MaskResult, ...]: ...


def run_sample(sample, prompts, detector, segmenter=None):
    return run_decoded_sample(sample, read_image(sample), prompts, detector, segmenter)


def run_decoded_sample(sample, image, prompts, detector, segmenter=None, *, max_masks=None):
    """Run the shared contract on a caller-supplied RGB image."""
    if image.mode != "RGB" or image.size != (sample.width, sample.height):
        raise ValueError("Decoded RGB image does not match the sample")
    result = detector.predict(sample, image, prompts)
    if (result.image_id, result.image_width, result.image_height) != (sample.image_id, *image.size):
        raise ValueError("Detector returned inconsistent sample metadata")
    classes = {prompt.class_id: prompt for prompt in prompts.entries}
    boxes = []
    detections = set()
    for detection in result.detections:
        prompt = classes.get(detection.class_id)
        if prompt is None or detection.label != prompt.label or detection.detection_id in detections:
            raise ValueError("Detector returned an inconsistent label or duplicate detection ID")
        if not isfinite(detection.confidence) or not 0 <= detection.confidence <= 1:
            raise ValueError("Detector returned an invalid confidence")
        if clip_box(detection.bbox_xyxy, *image.size) != tuple(detection.bbox_xyxy):
            raise ValueError("Detector box is outside the original image or degenerate")
        detections.add(detection.detection_id)
        if prompt.segmentation_eligible:
            boxes.append(BoxPrompt(detection.detection_id, detection.class_id, detection.bbox_xyxy))
    if max_masks is not None:
        if max_masks < 1:
            raise ValueError("max_masks must be positive")
        confidence = {d.detection_id: d.confidence for d in result.detections}
        boxes = sorted(boxes, key=lambda b: -confidence[b.detection_id])[:max_masks]
    masks = segmenter.predict(sample, image, tuple(boxes)) if segmenter and boxes else ()
    if segmenter and {(mask.detection_id, mask.class_id) for mask in masks} != {
            (box.detection_id, box.class_id) for box in boxes}:
        raise ValueError("Segmenter output does not match detection IDs and classes")
    if segmenter and len(masks) != len(boxes):
        raise ValueError("Segmenter returned duplicate masks")
    return image, result, masks


class MockDetector:
    name = "MOCK"

    def __init__(self, empty=False):
        self.empty = empty

    def predict(self, sample, image, prompts):
        rows = () if self.empty else (
            (prompt, 0.9, (0, 0, sample.width / 2, sample.height / 2), prompt.text)
            for prompt in prompts.entries
        )
        return build_result(sample, self.name, rows)
