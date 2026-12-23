# Validation protocol for person-guided PPE detection

Compare four profiles on all non-quarantined manifest validation images
with the provisional labels left intact. Use the same YOLO-World weights,
v3 text prompts, precision, device, and score settings across profiles.
The runner accepts a validation dataset directory. Ground truth is used for
scoring only. The 336-image split reported earlier remains frozen.

| Profile | Full image | Extra inference |
|---|---|---|
| full | 640 | None |
| multiscale | 640 + 960 | Existing class-aware fusion |
| person-ppe | 640 | Positive wearable PPE on padded person crops |
| person-ppe-torso | 640 | Same PPE crops plus explicit no_vest prompt recovery on upper torso crops |

In both crop profiles, start from the model's person boxes with confidence
at least 0.25 and dimensions at least 40 × 96 pixels. Crop at most six
people, highest person score first. Use 10% padding on the person crop.
Use the portion between 12% and 62% of person box height for the torso
crop. Keep a crop prediction if its center is in the underlying person or
torso region. Keep original scores. Deduplicate overlapping boxes between
views at class-specific IoU 0.55. Keep evidence from the full frame and use
a common maximum of 300 detector outputs. Keep no_vest evidence separate
from positive vest evidence. Missing PPE detections provide no evidence of
a violation. Expose no_* as candidates for human review.

Measure COCO AP50 and AP50:95 at a collection floor of 0.02, per-class AP,
and matched/unmatched counts and micro precision/recall at score 0.25.
Include COCO AP for small boxes and inspect ground truth misses at IoU
0.50. Use the same COCO image and class scope for all profiles. Report
latency p50/p95 on L40S and use five warm-up images per profile. Time
synchronized single-image detector calls and exclude image decode, metric
calculation, SAM 2, output serialization and model initialization. Save
crop counts with per-image results. Report every completed profile and
per-class regressions.

Use one-image CLI to run the same adapter on a new image without annotation.
It may optionally send eligible original-pixel boxes to SAM 2. This is an
image-based research prototype. Expanding to camera streams, confirming
compliance states, and measuring the production operating point require
independent data.
