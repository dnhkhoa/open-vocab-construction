"""Skip the second YOLO image scale when the frame has clear large person proposals."""
from .contracts import build_result
from .models import YoloWorld
from .ppe_roi import PERSON_SCORE
from .yolo_scale_fusion import fuse


FIRST_SIZE = 640
SECOND_SIZE = 960
MIN_PERSON_RESIZED_HEIGHT = 160
FUSION_IOU = .55


def second_pass_reason(detections, width, height):
    people = [d for d in detections if d.label == "person" and d.confidence >= PERSON_SCORE]
    if not people:
        return "no_confident_person"
    resize = FIRST_SIZE / max(width, height)
    if any((p.bbox_xyxy[3] - p.bbox_xyxy[1]) * resize < MIN_PERSON_RESIZED_HEIGHT for p in people):
        return "small_person_candidate"
    return None


class AdaptiveYoloWorld(YoloWorld):
    name = "yolo_world_adaptive"

    def __init__(self, device, confidence):
        super().__init__(device, confidence=confidence, image_size=FIRST_SIZE)
        self.metadata.update(second_imgsz=SECOND_SIZE, person_score=PERSON_SCORE,
                             min_person_height_at_first_size=MIN_PERSON_RESIZED_HEIGHT,
                             fusion_iou=FUSION_IOU)
        self.last_trace = None

    def predict(self, sample, image, prompts):
        self.last_trace = None
        self.image_size = FIRST_SIZE
        base = super().predict(sample, image, prompts)
        reason = second_pass_reason(base.detections, sample.width, sample.height)
        chosen = [(d, "size_640") for d in base.detections]
        if reason:
            self.image_size = SECOND_SIZE
            try:
                second = super().predict(sample, image, prompts)
            finally:
                self.image_size = FIRST_SIZE
            chosen.extend((d, "size_960") for d in second.detections)
            candidates = []
            for d, view in chosen:
                x1, y1, x2, y2 = d.bbox_xyxy
                candidates.append({"image_id": sample.image_id, "category_id": d.class_id,
                                   "score": d.confidence, "bbox": (x1,y1,x2-x1,y2-y1),
                                   "box": d, "view": view})
            chosen = [(row["box"], row["view"])
                      for row in fuse(candidates, FUSION_IOU, self.metadata["max_det"])]
        entries = {p.class_id: p for p in prompts.entries}
        result = build_result(sample, self.name, ((entries[d.class_id], d.confidence, d.bbox_xyxy, d.raw_phrase)
                                                  for d, _ in chosen))
        self.last_trace = {"crops": [], "second_pass_reason": reason,
                           "view_by_detection": {d.detection_id: view for d, (_,view)
                                                 in zip(result.detections, chosen, strict=True)}}
        return result
