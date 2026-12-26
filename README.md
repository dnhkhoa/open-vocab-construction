# Open-Vocabulary Detection for Construction Site Safety

*A Study on Open-Vocabulary Object Detection and Segmentation for Construction Site Safety Monitoring*

Upload a construction site photo. The system finds people and PPE from text prompts and lists each
person who **may** be missing a hard hat or a safety vest, for a human to confirm. It can also search
for other objects you type (for example `shovel` or `excavator`) and draw SAM 2 masks.

Two modes are available in the web UI:

| Mode | Model | Purpose |
|---|---|---|
| Accurate | LLMDet-base fine-tuned on this project's train split, per-person rules, CLIP torso check | Flags possibly missing hard hats and vests |
| Fast | YOLO-World v2-s, adaptive resolution | Quick detection; never reports PPE as missing, only "unknown" |

## Results

**Test split**, 336 images, scored once with the epoch, prompts, thresholds and rules already fixed:

| Model | Boxes kept from | AP50 | AP50:95 |
|---|---:|---:|---:|
| YOLO-World v2-s | 0.25 | 17.14 | 13.07 |
| Grounding DINO tiny | 0.35 | 36.22 | 27.55 |
| LLMDet-base, zero-shot | 0.35 | 39.20 | 29.07 |
| **LLMDet-base, fine-tuned (epoch 6)** | 0.35 | **61.00** | **42.35** |
| LLMDet-base, zero-shot | 0.20 | 42.35 | 30.94 |
| **LLMDet-base, fine-tuned (epoch 6)** | 0.20 | **63.16** | **43.27** |

A lower cut-off raises AP, so compare models at a similar one. Grounding DINO was prompted one phrase
at a time and both baselines ran in fp32; LLMDet used one joint prompt in fp16.

| Per-person warning on test (fine-tuned) | Precision | Recall |
|---|---:|---:|
| Possibly missing hard hat | 83.3% (105/126) | 82.0% (105/128) |
| Possibly missing vest, with the CLIP check used in the app | 95.5% (106/111) | 74.1% (106/143) |

**Validation split**, 329 images, used to choose the epoch and rules:

| Model | AP50 | AP50:95 |
|---|---:|---:|
| YOLO-World v2-s, adaptive | 30.74 | 21.48 |
| Grounding DINO tiny | 39.91 | 29.68 |
| LLMDet-base, zero-shot | 45.29 | 33.24 |
| **LLMDet-base, fine-tuned (epoch 6)** | **67.61** | **46.74** |

Labels in both splits come from the upstream datasets and have not been fully reviewed. There are no
ground-truth masks, so segmentation quality is not measured. Raw files are in [evidence/](evidence/).

## Repository layout

| Path | Contents |
|---|---|
| `api_moi/` | HTTP API (`GET /health`, `POST /analyze`) and the web UI in `api_moi/web` |
| `deploy/` | Server setup and start scripts; `open_ui.bat` opens the UI from Windows over SSH |
| `src/` | Dataset build, detectors, SAM 2, evaluation, earlier demo app |
| `outputs/claude_major_upgrade_20261210T1140Z/app/` | LLMDet detector, per-person PPE rules, model settings |
| `outputs/claude_major_upgrade_20261210T1140Z/scripts/` | Fine-tuning, torso classifier, evaluation |
| `configs/` | Classes, dataset sources, pinned model revisions |
| `tests/` | Unit tests |
| `evidence/` | Raw training log, settings and metric files behind the results |
| `docs/`, `PROJECT_CONTEXT.md` | Dataset, method and scope notes |

The long folder name under `outputs/` is kept because the code loads files from that path.

## What is not in this repository

Photos, datasets, model weights and run outputs are left out because of their size and because the
photos belong to third parties.

| Item | Where it comes from |
|---|---|
| Datasets: CSS, Construction-PPE, Pictor-PPE | `scripts/fetch_dataset_sources.sh`, then see [docs/dataset_rebuild_v1.md](docs/dataset_rebuild_v1.md). Check each source's licence before reuse. |
| YOLO-World, Grounding DINO tiny, SAM 2.1 tiny | Downloaded by `scripts/bootstrap_vast.sh` at pinned versions |
| CLIP ViT-B/32 | Downloaded by the `clip` package on first use |
| LLMDet-base | [iSEE-Laboratory/llmdet_base](https://huggingface.co/iSEE-Laboratory/llmdet_base), revision `3537869413e7dca01cfd86d6ab10553b72e4fe29` |
| Fine-tuned LLMDet, `ft/F1_llmdet_base_fed_e6/ckpt_e6/` | Trained in this project; ask the author or retrain (below) |
| Vest classifier, `vest_crop/head_v1/vest_crop_head.pt` | Trained in this project; ask the author or retrain (below) |

The last two paths are relative to `outputs/claude_major_upgrade_20261210T1140Z/`. The app checks both
files against the SHA-256 values in `app/upgrade_config.json`; after retraining, update those values.

## Run it

The scripts expect Linux, an NVIDIA GPU, `uv`, `tmux`, a Python 3.12 environment at `/venv/main` with
PyTorch 2.14.1+cu126, and this repository at `/workspace/open_vocab_construction_safety`. They were
used on Vast.ai PyTorch machines.

```bash
git clone https://github.com/dnhkhoa/open-vocab-construction.git /workspace/open_vocab_construction_safety
cd /workspace/open_vocab_construction_safety
bash scripts/bootstrap_vast.sh     # environment and public models
# copy the two trained files listed above into place
bash deploy/ensure_api.sh          # start the API on port 17080 and wait until it is ready
```

The API listens on `127.0.0.1` only. From your own computer, open a tunnel and visit
<http://127.0.0.1:17080>:

```bash
ssh -N -L 17080:127.0.0.1:17080 -p <SSH_PORT> root@<SERVER_IP>
```

On Windows you can instead set `HOST` and `PORT` in `deploy/open_ui.bat` and double-click it; it
starts the API, opens the browser and reconnects after a drop. To recreate the exact environment
used in the evaluation, use `deploy/setup_env.sh`.

## Retrain

Build the dataset first. Fine-tuning took 94 minutes and about 37 GB of GPU memory on an L40S.

```bash
P=.venv-runtime/bin/python
R=outputs/claude_major_upgrade_20261210T1140Z
D=data/processed/unified16_rebuild_candidate_v1
$P $R/scripts/ft_llmdet.py --dataset $D --base <LLMDET_BASE_FOLDER> --out $R/ft/my_run --epochs 6
$P $R/scripts/vest_crop.py train --dataset $D --out $R/vest_crop/my_head
```

## Tests

```bash
CUDA_VISIBLE_DEVICES="" .venv-runtime/bin/python -m unittest discover -s tests -v
```

## Third-party software

Ultralytics (YOLO-World) is AGPL-3.0. Grounding DINO and LLMDet are published under Apache-2.0.
