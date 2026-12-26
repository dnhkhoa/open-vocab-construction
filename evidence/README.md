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
