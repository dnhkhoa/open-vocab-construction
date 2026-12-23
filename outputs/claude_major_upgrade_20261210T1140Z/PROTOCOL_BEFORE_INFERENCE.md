# Pilot protocol (written 2026-12-10 ~12:00 UTC, before any new inference)

Run id: claude_major_upgrade_20261210T1140Z. Split: val only (329 images, 13 scored classes,
data/processed/unified16_rebuild_candidate_v1/annotations/instances_val.json, SHA-256 in
protected_before.sha256). Test is not run. Dataset, taxonomy, configs, checkpoints and src/ are not modified.

## Track A: detector candidates (zero-shot, no training)

| Arm | Repo / revision | Prompt mode | Box floor | Text thr. | Precision |
|---|---|---|---|---|---|
| A0 control (saved) | IDEA-Research/grounding-dino-tiny @ a2bb814 | per_phrase (13 forwards) | 0.20 | 0.25 (saved run) | fp32 |
| A0j control (new) | grounding-dino-tiny @ a2bb814 | joint (1 forward, 13 phrases) | 0.20 | none, argmax over phrase tokens | fp32 |
| A1 | IDEA-Research/grounding-dino-base @ 12bdfa3 | joint | 0.20 | argmax | fp32 |
| A2 | openmmlab-community/mm_grounding_dino_base_all @ b32293f | joint | 0.20 | argmax | fp32 |
| A3 | openmmlab-community/mm_grounding_dino_large_all @ 0445d0a | joint | 0.20 | argmax | fp32 |
| A4 | iSEE-Laboratory/llmdet_base @ 3537869 | joint | 0.20 | argmax | fp32 |
| A5 | iSEE-Laboratory/llmdet_large @ bec37f2 | joint | 0.20 | argmax | fp32 |

Prompts: v3 text from configs/taxonomy.json, unchanged, for every arm. Joint mode joins the 13 phrases
with ". ". Stage 2: the best joint arm by val AP50:95 (standard protocol) is also run per_phrase, so it can
be compared to A0 in the same prompt mode. No NMS in any arm (same as the existing adapter).

Selection metric: standard COCO AP50:95 on val (same evaluator rows as src.evaluate; reproduction
of saved baselines verified before any new run: DINO-tiny 39.91/29.68, YOLO 640+960 32.93/23.15).
Also reported: AP50, AP_small, per-class AP and GT counts, and a source-aware protocol (a class is
scored only on images whose source annotates that class; GT unchanged). Source-aware numbers are
reported next to, never instead of, the standard numbers.

Display threshold for the app: chosen afterwards on val by the operating point, reported separately
from AP (collection floor 0.20).

Latency: synchronized detector call, batch 1, warm-up 3 images excluded, median/p95 over the
remaining val images, plus peak allocated/reserved VRAM and model-load time. A separate end-to-end
benchmark (decode -> detector -> optional SAM 2 -> render) is done on a fixed 30-image sample, 1 load,
3 warm-up, each image once, SAM 2 on/off.

Budget: every arm < 15 min on the L40S. Weights 0.7-1.4 GB each (about 5.6 GB in all) in a separate
cache, .cache/hf_claude_upgrade, so the pinned shared cache is untouched.

## Track B: per-person PPE state (no negation prompt)

Hypothesis from the audit: the detectors do not handle negation prompts; no_hardhat/no_vest boxes
land on helmeted heads / vested torsos (DINO-tiny at 0.35: 92 no_hardhat boxes on hardhat GT, 81
no_vest boxes on vest GT). Instead derive state per predicted person from POSITIVE evidence:

1. Persons: predicted person boxes (score >= 0.35 for DINO family, 0.25 for YOLO).
2. Regions from the person box with fixed ratios estimated on the TRAIN split GT only
   (head = top band, torso = upper-middle band); no val GT or GT boxes used at inference.
3. Evidence: the max score of a predicted hardhat (vest) box whose overlap with the region is
   >= 0.5 of the PPE box area and which is assigned to at most one person (greedy by score).
4. State: has_ppe if evidence >= t_pos; missing if evidence < t_neg AND the region is assessable
   (person box height >= h_min px, person score >= s_min, region not mostly covered by another person
   box in front); otherwise insufficient_evidence. A missed PPE box therefore never becomes "missing"
   unless the region is assessable.
5. Thresholds t_pos, t_neg, h_min chosen on val and reported as such (no independent set yet).

Scoring (val, sources whose labels define the state: CSS and Construction-PPE for vest/no_vest and
hardhat/no_hardhat; Pictor excluded because it has no no_* labels):
- GT person state from GT boxes: vest (no_vest) GT box overlapping the GT person (>= 0.5 of its area).
  No torso label -> GT state unknown, excluded from precision/recall and counted.
- Predicted person matched to GT person by IoU >= 0.5 (greedy by score). Unmatched GT persons count
  as not assessed.
- Report: precision/recall of "missing", false alarms, coverage and the insufficient_evidence rate.
- Also emit derived no_vest / no_hardhat boxes (region box, score = person score x (1 - evidence))
  and score them with the same COCO no_* AP as the direct prompt, for a like-for-like comparison.
