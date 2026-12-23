"""Model adapters. Both detectors pass original-pixel boxes to the same SAM 2 adapter."""
import hashlib
import json
import os
from pathlib import Path

from .config import ROOT
from .contracts import MaskResult, build_result, normalized_cxcywh_to_xyxy

os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))


def model_revision(repo):
    return json.loads((ROOT / "configs/hf_revisions.json").read_text())[repo]


def model_snapshot(repo, revision):
    path = ROOT / ".cache/hf/hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Pinned model snapshot missing: {path}")
    return path


class GroundingDino:
    name = "grounding_dino"

    def __init__(self, device, confidence=0.35, text_threshold=0.25):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.confidence = confidence
        self.text_threshold = text_threshold
        repo = "IDEA-Research/grounding-dino-tiny"
        revision = model_revision(repo)
        self.metadata = {"repo": repo, "revision": revision, "confidence": confidence,
                         "text_threshold": text_threshold, "prompt_mode": "one_phrase_per_forward"}
        self.processor = AutoProcessor.from_pretrained(model_snapshot(repo, revision), local_files_only=True,
                                                        use_fast=False)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_snapshot(repo, revision), local_files_only=True, use_safetensors=True
        ).to(device).eval()

    def predict(self, sample, image, prompts):
        rows = []
        pixels = self.processor.image_processor(image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            for prompt in prompts.entries:
                inputs = self.processor.tokenizer(prompt.text.lower().rstrip(".") + ".",
                                                  return_tensors="pt").to(self.device)
                output = self.model(**pixels, **inputs)
                scores = output.logits[0].sigmoid().amax(dim=-1)
                keep = scores > self.confidence
                processed = self.processor.post_process_grounded_object_detection(
                    output, inputs.input_ids, threshold=self.confidence,
                    text_threshold=self.text_threshold, target_sizes=[(sample.height, sample.width)]
                )[0]
                normalized = output.pred_boxes[0][keep].float().cpu().tolist()
                for score, box, phrase in zip(processed["scores"].tolist(), normalized,
                                              processed["text_labels"], strict=True):
                    xyxy = normalized_cxcywh_to_xyxy(box, sample.width, sample.height)
                    if xyxy is not None:
                        rows.append((prompt, score, xyxy, phrase))
        return build_result(sample, self.name, rows)


class YoloWorld:
    name = "yolo_world"

    def __init__(self, device, confidence=0.25, iou=0.7, image_size=640):
        from ultralytics import YOLOWorld

        path = ROOT / "checkpoints/yolov8s-worldv2.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = (ROOT / "configs/yolo_checkpoint.sha256").read_text().split()[0]
        if digest != expected:
            raise ValueError("YOLO-World checkpoint failed SHA-256 validation")
        self.device = device
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.metadata = {"checkpoint": path.name, "sha256": digest, "confidence": confidence,
                         "iou": iou, "imgsz": image_size, "max_det": 300, "prompt_mode": "joint"}
        self.model = YOLOWorld(str(path)).to(device)
        self._vocabulary = None

    def predict(self, sample, image, prompts):
        vocabulary = tuple(prompt.text for prompt in prompts.entries)
        if vocabulary != self._vocabulary:
            self.model.set_classes(list(vocabulary))
            self._vocabulary = vocabulary
        result = self.model.predict(image, device=self.device, conf=self.confidence,
                                    iou=self.iou, imgsz=self.image_size, max_det=300,
                                    verbose=False, save=False)[0]
        if tuple(result.orig_shape) != (sample.height, sample.width):
            raise ValueError("YOLO-World returned an unexpected source image shape")
        rows = ((prompts.entries[int(index)], score, box, vocabulary[int(index)])
                for index, score, box in zip(result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                                             result.boxes.xyxy.cpu().tolist(), strict=True))
        return build_result(sample, self.name, rows)


class Sam2:
    name = "sam2.1-hiera-tiny"

    def __init__(self, device, chunk_size=8):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.device = device
        self.chunk_size = chunk_size
        repo = "facebook/sam2.1-hiera-tiny"
        revision = model_revision(repo)
        self.metadata = {"repo": repo, "revision": revision, "multimask_output": False,
                         "chunk_size": chunk_size}
        self.processor = Sam2Processor.from_pretrained(model_snapshot(repo, revision), local_files_only=True)
        self.model = Sam2Model.from_pretrained(model_snapshot(repo, revision), local_files_only=True,
                                               use_safetensors=True).to(device).eval()

    def predict(self, sample, image, boxes):
        import numpy as np
        from pycocotools.mask import encode

        outputs = []
        with self.torch.inference_mode():
            cached = None
            for start in range(0, len(boxes), self.chunk_size):
                chunk = boxes[start:start + self.chunk_size]
                inputs = self.processor(images=image, input_boxes=[[list(box.bbox_xyxy) for box in chunk]],
                                        return_tensors="pt").to(self.device)
                sizes = inputs.pop("original_sizes")
                if cached is not None:
                    inputs.pop("pixel_values")
                    inputs["image_embeddings"] = cached
                result = self.model(**inputs, multimask_output=False)
                cached = result.image_embeddings
                masks = self.processor.post_process_masks(result.pred_masks.float().cpu(), sizes.cpu())[0]
                scores = result.iou_scores[0].float().cpu().tolist()
                for box, mask, score in zip(chunk, masks, scores, strict=True):
                    data = encode(np.asfortranarray(mask[0].numpy().astype(np.uint8)))
                    data["counts"] = data["counts"].decode("ascii")
                    outputs.append(MaskResult(box.detection_id, box.class_id, data, float(score[0])))
        return tuple(outputs)
