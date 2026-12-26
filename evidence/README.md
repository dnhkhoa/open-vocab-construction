# Evidence for the reported numbers

Raw outputs copied from the training server. No photos, labels or weights are included.

## Fine-tuning (`train/`)

LLMDet-base (`3537869413e7dca01cfd86d6ab10553b72e4fe29`), fine-tuned on the 3,865 training images only.

| Setting | Value |
|---|---|
| Epochs | 6 (967 steps each) |
| Optimizer | AdamW, weight decay 1e-4, gradient clipping 0.1 |
| Learning rate | 1e-4, backbone x0.1, 200 warm-up steps, x0.1 from epoch 5 |
| Batch | 2, accumulated twice (effective 4) |
| Precision | bf16 autocast |
| Augmentation | Horizontal flip 0.5, shuffled per-source prompts |
| Frozen / trainable parameters | 108.9 M (text encoder) / 124.1 M |
| Seed | 0 |
| GPU, time, peak memory | L40S, 94 minutes, 36.8 GB |
| Epoch 6 checkpoint SHA-256 | `570806b73117f436844ea834da26c535d8ea70838e53ee16a44151036a4e7c61` |

Loss is the last logged value of each epoch; AP is on the 329 validation images. Epochs 1, 3 and 5 were not evaluated.

| Epoch | Loss | AP50 | AP50:95 | AP small |
|---|---:|---:|---:|---:|
| Zero-shot | | 45.29 | 33.24 | 15.84 |
| 1 | 27.55 | | | |
| 2 | 21.50 | 65.08 | 44.56 | 20.04 |
| 3 | 19.93 | | | |
| 4 | 19.06 | 66.41 | 44.90 | 17.86 |
| 5 | 17.62 | | | |
| **6 (chosen)** | 17.44 | **67.61** | **46.74** | 19.67 |

Files: `train_config.json`, `train_log.jsonl` (every 50 steps), `vest_head_train_report.json` (CLIP vest
check), `environment.txt`, `pip_freeze.txt`.

## Validation (`val/`)

Settings: v3 prompts in one joint prompt, fp16, boxes kept from score 0.20. AP is the mean over the 13
prompted classes. In `finetuned_e6_person_vest_with_crop_check.json`, the app uses rule `V3`.
The epoch and rules were chosen on this split, so these numbers may be optimistic.

## Test (`test/`)

Run once on 2026-12-26 on all 336 test images (2,797 boxes in the 13 classes), no failed images, on an
RTX 4090. Joint v3 prompt, fp16, boxes kept from score 0.20. Nothing was tuned on these results. The
`*_cut035` entries in `ap.json` rescore the same predictions after dropping boxes below 0.35.

| Run | AP50 | AP50:95 | AP small |
|---|---:|---:|---:|
| Fine-tuned, from 0.20 | 63.16 | 43.27 | 20.55 |
| Fine-tuned, from 0.35 | 61.00 | 42.35 | 19.51 |
| Zero-shot, from 0.20 | 42.35 | 30.94 | 10.69 |
| Zero-shot, from 0.35 | 39.20 | 29.07 | 9.26 |

Per class, from 0.20:

| Class | Boxes | Fine-tuned AP50 | AP50:95 | Zero-shot AP50 | AP50:95 |
|---|---:|---:|---:|---:|---:|
| person | 868 | 91.06 | 70.23 | 87.84 | 68.79 |
| hardhat | 549 | 85.30 | 56.86 | 82.19 | 54.38 |
| no_hardhat | 138 | 29.00 | 11.18 | 8.44 | 4.25 |
| vest | 252 | 89.40 | 66.31 | 40.08 | 29.28 |
| no_vest | 158 | 30.96 | 16.58 | 11.08 | 5.41 |
| mask | 28 | 76.86 | 42.38 | 54.46 | 36.87 |
| no_mask | 78 | 16.42 | 4.35 | 0.16 | 0.02 |
| gloves | 200 | 81.51 | 68.69 | 79.37 | 68.63 |
| boots | 243 | 63.04 | 50.04 | 56.50 | 45.65 |
| goggles | 70 | 89.17 | 61.91 | 67.19 | 46.79 |
| safety_cone | 92 | 40.71 | 14.24 | 24.54 | 10.00 |
| machinery | 80 | 83.34 | 67.30 | 22.55 | 18.73 |
| vehicle | 41 | 44.31 | 32.42 | 16.12 | 13.46 |

Per-person warnings, on the CSS and Construction-PPE images. "Outside" counts warnings on people whose
label is unknown, ambiguous or absent, which precision does not include.

| Warning | Model | Precision | Recall | False alarms | Outside |
|---|---|---:|---:|---:|---:|
| Missing hard hat | Fine-tuned | 83.3% (105/126) | 82.0% (105/128) | 21 | 33 |
| Missing hard hat | Zero-shot | 79.4% (81/102) | 63.3% (81/128) | 21 | 37 |
| Missing vest, detector only | Fine-tuned | 93.3% (111/119) | 77.6% (111/143) | 8 | 18 |
| Missing vest, with CLIP check (app) | Fine-tuned | 95.5% (106/111) | 74.1% (106/143) | 5 | 17 |
| Missing vest, detector only | Zero-shot | 73.3% (55/75) | 38.5% (55/143) | 20 | 20 |
| Missing vest, with CLIP check | Zero-shot | 89.6% (69/77) | 48.3% (69/143) | 8 | 17 |

`*_predictions.csv` holds every box, `sha256.txt` the hashes of weights, labels and scripts, and
`evidence/scripts/` the exact scripts (`run_eval.sh`).

## Same-machine check (`val_rtx4090/`)

Before the test run, the validation split was run again on the RTX 4090: AP50 67.66 and AP50:95 46.75,
against 67.61 and 46.74 on the L40S. Hard hat warnings were 100/123 (101/124 before) and vest warnings
101/108 (101/107 before). Library versions are the same; small score differences between GPUs remain.
