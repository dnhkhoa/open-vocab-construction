"""Fine-tune LLMDet-base (MM-Grounding-DINO arch) on the TRAIN split only.

Federated prompts: each training image is prompted only with the v3 class phrases that its
source dataset annotates (scope from TRAIN annotations), so the model is never taught that an
unannotated class (e.g. boots in Pictor) is background. Text encoder frozen (keeps the
open-vocabulary language side), backbone lr x0.1, as in the mmdet Grounding-DINO finetune recipe.
Val is never read here; checkpoints are evaluated afterwards with hf_ovd_run.py + eval_runs.py.
"""
import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from PIL import Image
from src.config import load_prompts  # noqa: E402
from src.dataset import safe_path  # noqa: E402


def patch_hf_label_offsets():
    """transformers 4.57.6 GroundingDinoImageLoss offsets image i's class labels by len(label_maps[i])
    instead of the cumulative count of the earlier images. That is only right when every image in the
    batch has the same number of phrases; federated prompts differ per source, so use the cumulative sum."""
    from transformers.loss import loss_grounding_dino as L

    def fixed(self, outputs, targets, indices):
        logits = outputs["logits"]
        sizes = [len(m) for m in outputs["label_maps"]]
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        class_labels = torch.cat([t["class_labels"][J] + offsets[i]
                                  for i, (t, (_, J)) in enumerate(zip(targets, indices))])
        label_maps = torch.cat(outputs["label_maps"], dim=0)
        idx = self._get_source_permutation_idx(indices)
        onehot = torch.zeros_like(logits, device=logits.device, dtype=torch.long)
        onehot[idx] = label_maps[class_labels].to(torch.long)
        return onehot

    L.GroundingDinoImageLoss._get_target_classes_one_hot = fixed


def build_items(dataset, prompts):
    doc = json.loads((dataset / "annotations/instances_train.json").read_text(encoding="utf-8"))
    allowed = {p.class_id for p in prompts}
    src_of = {im["id"]: im.get("source", "unknown") for im in doc["images"]}
    scope = defaultdict(set)
    anns = defaultdict(list)
    for a in doc["annotations"]:
        if a["category_id"] in allowed and not a.get("iscrowd", 0):
            scope[src_of[a["image_id"]]].add(a["category_id"])
            if a["bbox"][2] >= 1 and a["bbox"][3] >= 1:
                anns[a["image_id"]].append(a)
    items = []
    for im in doc["images"]:
        if (im.get("status") or "").lower() == "quarantine":
            continue
        items.append({"path": safe_path(dataset, im["file_name"]), "id": im["id"], "w": im["width"],
                      "h": im["height"], "source": src_of[im["id"]], "anns": anns[im["id"]]})
    return items, {k: sorted(v) for k, v in scope.items()}


def make_text(phrases):
    return ". ".join(p.lower().rstrip(".") for p in phrases) + "."


def collate(batch, processor, prompts_by_id, scope, train):
    images, texts, annos = [], [], []
    for it in batch:
        img = Image.open(it["path"]).convert("RGB")
        anns = [dict(a) for a in it["anns"]]
        if train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            for a in anns:
                x, y, w, h = a["bbox"]; a["bbox"] = [it["w"] - x - w, y, w, h]
        cls = list(scope[it["source"]])
        if train:
            random.shuffle(cls)
        index = {c: i for i, c in enumerate(cls)}
        texts.append(make_text([prompts_by_id[c] for c in cls]))
        images.append(img)
        annos.append({"image_id": it["id"], "annotations": [
            {"bbox": a["bbox"], "category_id": index[a["category_id"]], "area": a["bbox"][2] * a["bbox"][3],
             "iscrowd": 0} for a in anns]})
    enc = processor.image_processor(images, annotations=annos, return_tensors="pt")
    tok = processor.tokenizer(texts, padding="longest", return_tensors="pt")
    return enc, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--base", required=True, help="local snapshot dir of llmdet_base")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--save-epochs", default="2,4,6")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone-mult", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--drop-epoch", type=int, default=5, help="lr x0.1 from this epoch (1-based)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    patch_hf_label_offsets()
    prompts = load_prompts("v3").entries
    prompts_by_id = {p.class_id: p.text for p in prompts}
    items, scope = build_items(a.dataset, prompts)
    processor = AutoProcessor.from_pretrained(a.base, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(a.base, local_files_only=True,
                                                                use_safetensors=True)
    model.config.auxiliary_loss = True
    model.to("cuda:0").train()
    groups = {"backbone": [], "other": []}
    frozen = 0
    for n, p in model.named_parameters():
        if "text_backbone" in n:
            p.requires_grad_(False); frozen += p.numel(); continue
        groups["backbone" if ".backbone." in n else "other"].append(p)
    opt = torch.optim.AdamW([{"params": groups["other"], "lr": a.lr},
                             {"params": groups["backbone"], "lr": a.lr * a.backbone_mult}], weight_decay=1e-4)
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = math.ceil(len(items) / (a.bs * a.accum))
    save_epochs = {int(x) for x in a.save_epochs.split(",") if x}
    meta = {"base": a.base, "train_images": len(items), "scope_from_train": scope, "epochs": a.epochs,
            "lr": a.lr, "backbone_mult": a.backbone_mult, "bs": a.bs, "accum": a.accum, "effective_bs": a.bs * a.accum, "drop_epoch": a.drop_epoch,
            "frozen_text_params": frozen, "trainable_params": sum(p.numel() for g in groups.values() for p in g),
            "precision": "bf16 autocast", "aug": "hflip 0.5, shuffled federated prompt", "seed": a.seed,
            "steps_per_epoch": steps_per_epoch, "torch": torch.__version__}
    (a.out / "train_config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    log = (a.out / "train_log.jsonl").open("a")
    step, t0 = 0, time.time()
    for ep in range(1, a.epochs + 1):
        mult = 0.1 if ep >= a.drop_epoch else 1.0
        random.shuffle(items)
        run, nb = defaultdict(float), 0
        micro = 0
        opt.zero_grad(set_to_none=True)
        for b in range(0, len(items), a.bs):
            warm = min(1.0, (step + 1) / 200)
            for g, lr0 in zip(opt.param_groups, base_lrs):
                g["lr"] = lr0 * mult * warm
            enc, tok = collate(items[b:b + a.bs], processor, prompts_by_id, scope, True)
            labels = [{k: v.to("cuda:0") for k, v in l.items()} for l in enc.pop("labels")]
            enc = {k: v.to("cuda:0") for k, v in enc.items()}
            tok = {k: v.to("cuda:0") for k, v in tok.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc, **tok, labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"non-finite loss at step {step}, skip micro-batch", flush=True)
                continue
            (loss / a.accum).backward()
            micro += 1
            run["loss"] += loss.item(); nb += 1
            for k, v in (out.loss_dict or {}).items():
                if k in ("loss_ce", "loss_bbox", "loss_giou"):
                    run[k] += float(v)
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for g in groups.values() for p in g], 0.1)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == 1:
                rec = {"epoch": ep, "step": step, "lr": opt.param_groups[0]["lr"],
                       **{k: v / nb for k, v in run.items()}, "elapsed_s": time.time() - t0,
                       "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if a.max_steps and step >= a.max_steps:
                print(f"smoke done {step} steps {time.time() - t0:.1f}s", flush=True); return
        if ep in save_epochs:
            d = a.out / f"ckpt_e{ep}"
            model.save_pretrained(d, safe_serialization=True); processor.save_pretrained(d)
            print(f"saved {d} at {time.time() - t0:.0f}s", flush=True)
    (a.out / "DONE").write_text(f"{time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
