# Project context

English title — A Study on Open-Vocabulary Object Detection and Segmentation for Construction Site Safety Monitoring.
Vietnamese title — Nghiên cứu phát hiện và phân đoạn đối tượng theo từ vựng mở để giám sát an toàn công trường xây dựng.

This repository was reconstructed on Vast.ai without the old source or a
complete dataset backup. The restored package contains 272 original
validation images with COCO image IDs, record IDs, and SHA-256 hashes. It
also contains previously exported v2 prediction artifacts. It has no
complete historical COCO ground truth for this validation set. The
replacement three-source dataset is now available at
data/processed/unified16_rebuild_candidate_v1, with a distinct
annotation pool at data/processed/annotation_pool16_rebuild_v1. Its
source boxes and splits are provisional. No ground-truth segmentation
masks are available. See docs/dataset_rebuild_v1.md for source revisions
and differences from the older dataset.

## Scope

Historically the annotation pool contained 5,001 images from CSS,
Construction-PPE and Pictor-PPE. The unified candidate contained 3,241
images (2,629 train, 272 val, 340 test). CHV was kept apart. These counts
are historical context. Verify source and splits separately if a full
dataset becomes available.

The working 16-class taxonomy lives in configs/taxonomy.json. The 13
classes with a text prompt are the initial model evaluation scope.
no_gloves, no_boots and no_goggle were excluded from the earlier
benchmark scope. The new Construction-PPE release supplies source boxes
for them in the new candidate. They still require semantic review and
explicit new prompts for model comparison. A no_* label describes a visible PPE state.
It is ineligible for SAM 2 in this pipeline. For manual review, record
indeterminate when the relevant body region is too small, occluded, or
appears in a crop with insufficient evidence.

## Research questions

1. How do the two open-vocabulary detectors differ in COCO box AP on reviewed site photos?
2. How does an explicit torso-based no_vest prompt affect spatial localization and detection AP?
3. Which classes and sources account for more missed or spatially inaccurate detections?
4. How much of segmentation performance depends on detector localization versus ground-truth box prompts?
5. What is the latency and detection-quality trade-off under a recorded GPU, precision, and batch size?

## Design and evaluation

Original RGB + prompts -> detector adapter -> original-pixel XYXY ->
eligible box prompts -> SAM 2 instance masks -> JSON and gallery.

Use AP50, AP50:95 and per-class AP for detection, and segmentation AP
once human mask GT is available. Use validation for development and keep
test held out. Separate model-specific confidence scores from metrics.
Compare rates and latency under matching hardware and settings.
New runs use the Transformers model ports for Grounding DINO and SAM 2,
and Ultralytics for YOLO-World. Exact reproduction of the old binaries,
weights and experimental metrics cannot be established from recovered files.
