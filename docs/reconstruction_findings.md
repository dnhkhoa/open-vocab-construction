# Vast reconstruction — validated v3 and visual checks

The data archive SHA-256 and individual manifest image hashes matched the
recovered files. All 272 originals decode as RGB, with 65 CSS, 87
Construction-PPE and 120 Pictor-PPE images. There are 121 non-square images.
One historical QA archive covers person/hardhat only and records unmatched
events. A full COCO split and human segmentation masks were unavailable.

## Real model output on the L40S

| Model with SAM 2.1 Hiera Tiny | Images | Boxes | Masks | Images with zero boxes |
| --- | ---: | ---: | ---: | ---: |
| Grounding DINO, prompt v3 | 272 | 4,232 | 3,340 | 0 |
| YOLO-World, prompt v3 | 272 | 933 | 889 | 20 |

The per-image JSON checks passed for IDs, box bounds, class routing and
mask RLE geometry. Neither branch had an empty RLE mask. Timings on this
machine were about 1.230 s (DINO) and 0.046 s (YOLO) median per image,
including data decoding, detector and SAM 2, excluding the first sample
and excluding visualization/file export. Project batch size was 1. DINO
ran 13 forward passes per image and YOLO used a joint vocabulary. These
are pipeline timings for the recorded settings. Predictions do not score
semantics or localization without human annotations.

## Three targeted visual checks

The sample takes the largest overlap between a DINO no_vest box and a
DINO person box for each source. It intentionally focuses on potential
localization failures. It cannot estimate error prevalence.

| Image ID / source | Evidence | Review action |
| --- | --- | --- |
| 68 / Construction-PPE | A reflective red vest is visible. DINO outputs vest at 0.866 and two no_vest boxes, one at 0.456 over essentially the same torso and one at 0.374 with person IoU 0.990. YOLO outputs person and vest. | Record contradictory DINO output and label this case for semantic and spatial review. |
| 65 / CSS | A close-up of a person putting on a face mask, with no visible construction activity. DINO outputs no_vest at 0.399 with person IoU 0.989. | Confirm scope with the team and review candidate inclusion. Keep the source untouched. |
| 253 / Pictor-PPE | The nearest standing worker wears a gray jacket. The DINO no_vest box at 0.352 covers his head to shoes with person IoU 0.982. DINO also outputs vest on the jacket. | Apply the upper-torso geometry rule when reviewing the GT, and keep PPE for distant workers indeterminate when too small. |

Use outputs/verification/review_contact_sheet.jpg to see the original
and two overlays. The overlap above is between predictions, not GT IoU.
A revised prompt cannot on its own guarantee absence reasoning or a
correct torso box. Validation results should report semantic confusion
and localization mistakes separately once examples have been reviewed.

## Rebuild limits

The original code, original dependencies and complete Git history were
unavailable. The replacement uses the published Transformers ports of
Grounding DINO and SAM 2.1 and pinned Ultralytics and CLIP. Original
metrics and new prediction counts belong to different runs. Training
and research AP require reviewed labels and the independent splits.

## Prompt v2/v3 on the reconstructed environment

| Detector | v2 no_vest boxes | v3 no_vest boxes | v2 images with no_vest | v3 images with no_vest |
| --- | ---: | ---: | ---: | ---: |
| Grounding DINO | 405 | 265 | 264 | 217 |
| YOLO-World, confidence 0.25 | 0 | 0 | 0 | 0 |

DINO had 169 one-to-one spatial matches with IoU at least 0.50 between
v2 and v3 boxes. Fifty-two images lost all no_vest predictions and five
gained at least one. This compares outputs on the same unmodified images
with the same detector settings. It cannot tell whether v3 improved AP.
The v2 reruns used detection alone because SAM 2 is downstream and does
not modify the detection outputs. See outputs/verification for the
comparison JSON and the no_vest review CSV, sorted by overlap with the
predicted person box.

## YOLO-World no_vest diagnostics on validation

| Setup | Confidence | no_vest boxes | Images with no_vest |
| --- | ---: | ---: | ---: |
| v3, joint vocabulary | 0.25 | 0 | 0 |
| v3, joint vocabulary | 0.05 | 22 | 22 |
| v3, only no_vest prompt | 0.25 | 29 | 29 |

The single-prompt run also predicted no_vest for image 68, where a red
reflective vest is visibly present. Treat both diagnostic runs as
qualitative evidence. Their outputs do not justify changing the baseline
threshold or replacing the joint vocabulary. Revisit the deployment
decision after human review differentiates classification errors,
whole-person instead of upper-torso boxes and bodies too small to judge.

## Handoff

Open outputs/index.html for the offline demo. New runs, historical
predictions and diagnostic variants have separate output paths.
The pinned environment, checkpoint hashes and per-run validation are
under outputs/verification. The recovery archive is in data/recovery.
