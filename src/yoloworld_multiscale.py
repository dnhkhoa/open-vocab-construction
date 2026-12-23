"""Optional YOLO-World adapter that merges two native image sizes without changing the baseline."""
from .contracts import build_result
from .models import YoloWorld
from .yolo_scale_fusion import fuse


class MultiscaleYoloWorld(YoloWorld):
    name = "yolo_world_multiscale"

    def __init__(self, device, *, score_cutoff=.25, collection_floor=.02,
                 image_sizes=(640,960), fusion_iou=.55):
        if not 0 < collection_floor <= score_cutoff <= 1:
            raise ValueError("Output cutoff must be at or above the positive collection floor")
        if len(image_sizes) != 2 or image_sizes[0] == image_sizes[1] or any(
                size < 64 or size % 32 for size in image_sizes):
            raise ValueError("Choose two different YOLO image sizes divisible by 32")
        if not 0 < fusion_iou <= 1:
            raise ValueError("Fusion IoU must be in (0, 1]")
        super().__init__(device, confidence=collection_floor, image_size=image_sizes[0])
        self.image_sizes = image_sizes
        self.score_cutoff = score_cutoff
        self.fusion_iou = fusion_iou
        self.metadata = {**self.metadata, "image_sizes": list(image_sizes),
                         "fusion_iou": fusion_iou, "score_cutoff": score_cutoff}

    def predict(self, sample, image, prompts):
        candidates = []
        by_class = {row.class_id: row for row in prompts.entries}
        for size in self.image_sizes:
            self.image_size = size
            result = super().predict(sample,image,prompts)
            for det in result.detections:
                x1,y1,x2,y2 = det.bbox_xyxy
                candidates.append({"image_id": sample.image_id, "category_id": det.class_id,
                                    "bbox": (x1,y1,x2-x1,y2-y1), "score": det.confidence,
                                    "detection": det})
        kept = fuse(candidates, self.fusion_iou, self.metadata["max_det"])
        rows = ((by_class[entry["category_id"]], entry["score"], entry["detection"].bbox_xyxy,
                 entry["detection"].raw_phrase) for entry in kept if entry["score"] >= self.score_cutoff)
        return build_result(sample,self.name,rows)
