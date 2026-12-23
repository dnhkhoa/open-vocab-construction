# Integration contract v1

Detector.predict(sample, image, prompts) in src/pipeline.py accepts
ImageSample (stable record_id and original COCO image_id when available),
an RGB Pillow image at source dimensions and PromptSet. It returns
DetectionResult. Every DetectionRecord has detection_id, class_id,
label, confidence, bbox_xyxy and optional raw_phrase.

All boxes are continuous original-pixel [x1, y1, x2, y2] edges, bounded
by [0, width] and [0, height]. Grounding DINO converts its normalized
cxcywh output using original width and height. YOLO-World already offers
original-pixel xyxy after its own letterbox reversal. Class mapping
uses the explicit prompt entry for each DINO forward and the fixed
prompt order for each YOLO class index.

ImageSegmenter.predict(sample, image, boxes) accepts a tuple of BoxPrompt
(detection_id, class_id, bbox_xyxy). It returns a tuple of MaskResult
(detection_id, class_id, segmentation, model_score). Segmentation is COCO
compressed RLE with source [height, width] and ASCII counts. A model_score
is SAM's estimated mask quality. The pipeline validates one mask per
eligible detection ID. no_* are ineligible. Empty detections bypass SAM.

Example of a successful empty detection result (core schema):

    {
      "image_id": 41,
      "image_width": 800,
      "image_height": 200,
      "detector_name": "grounding_dino",
      "detections": []
    }

The CLI adds record_id, schema_version, detector metadata, latency,
is_mock and masks to each file. To verify the interface:

    CUDA_VISIBLE_DEVICES="" .venv-runtime/bin/python -m unittest discover -s tests -v
