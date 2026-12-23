"""Run a Hugging Face zero-shot (Grounding-DINO family) detector on val and write run JSON
in the same per-image schema as src.cli, so saved-run tools and the COCO evaluator apply.

Class assignment is done from token logits: for each query, a class score is the max sigmoid
logit over the tokens of that class phrase; the query takes the argmax class. With one phrase
per forward this equals the existing adapter's behaviour (amax over the phrase tokens).
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from src.config import load_prompts  # noqa: E402
from src.contracts import normalized_cxcywh_to_xyxy  # noqa: E402
from src.dataset import load_coco, read_image  # noqa: E402


class HFGroundedDetector:
    def __init__(self, repo, revision, device, floor, mode, dtype="fp32", cache_dir=None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.device, self.floor, self.mode = device, floor, mode
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        self.processor = AutoProcessor.from_pretrained(repo, revision=revision, cache_dir=cache_dir)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            repo, revision=revision, cache_dir=cache_dir, use_safetensors=True).to(device).eval()
        self.name = repo.split("/")[-1]
        self.metadata = {"repo": repo, "revision": revision, "box_floor": floor, "prompt_mode": mode,
                         "precision": dtype, "class_assignment": "argmax over max-token sigmoid per phrase",
                         "nms": None}

    def _spans(self, phrases):
        tok = self.processor.tokenizer
        text, spans = "", []
        for p in phrases:
            start = len(text)
            text += p.lower().rstrip(".")
            spans.append((start, len(text)))
            text += ". "
        enc = tok(text.strip(), return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        token_sets = []
        for s, e in spans:
            token_sets.append([i for i, (a, b) in enumerate(offsets) if b > a and a >= s and b <= e])
        return enc, token_sets

    def predict(self, image, width, height, prompts):
        torch = self.torch
        pixels = self.processor.image_processor(image, return_tensors="pt").to(self.device)
        groups = [[p] for p in prompts] if self.mode == "per_phrase" else [list(prompts)]
        rows = []
        # fp16 = autocast on an fp32 model (casting the whole model fails in the text branch)
        amp = torch.autocast("cuda", dtype=torch.float16, enabled=self.dtype == torch.float16)
        with torch.inference_mode(), amp:
            for group in groups:
                enc, token_sets = self._spans([p.text for p in group])
                enc = enc.to(self.device)
                out = self.model(**pixels, **enc)
                prob = out.logits[0].float().sigmoid()  # queries x tokens
                cls_scores = torch.stack([prob[:, ts].amax(dim=-1) for ts in token_sets], dim=-1)
                score, idx = cls_scores.max(dim=-1)
                keep = score > self.floor
                boxes = out.pred_boxes[0].float()[keep].cpu().tolist()
                for s, i, b in zip(score[keep].cpu().tolist(), idx[keep].cpu().tolist(), boxes):
                    xyxy = normalized_cxcywh_to_xyxy(b, width, height)
                    if xyxy is not None:
                        rows.append((group[i], float(s), xyxy))
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--mode", choices=["per_phrase", "joint"], required=True)
    ap.add_argument("--floor", type=float, default=0.20)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()
    import torch
    a.output.mkdir(parents=True, exist_ok=False)
    prompts = load_prompts("v3").entries
    samples = load_coco(a.dataset / f"annotations/instances_{a.split}.json", a.dataset)
    if a.limit:
        samples = samples[:a.limit]
    t0 = time.perf_counter()
    det = HFGroundedDetector(a.repo, a.revision, "cuda:0", a.floor, a.mode, a.dtype, a.cache_dir)
    torch.cuda.synchronize(); load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    meta = {"schema_version": 1, "detector": det.name, "prompts": "v3", "partition": a.split, "device": "cuda:0",
            "batch_size": 1, "is_mock": False, "exploratory": True, "detector_config": det.metadata,
            "segmenter_config": None, "torch": torch.__version__, "precision": a.dtype,
            "gpu": torch.cuda.get_device_name(0), "model_load_seconds": load_s,
            "latency_scope": "synchronized detector call (preprocess+forward+decode), excludes image decode/export",
            "warmup_images": a.warmup}
    items = []
    for k, s in enumerate(samples):
        img = read_image(s)  # same decode as src.cli / existing val runs
        torch.cuda.synchronize(); st = time.perf_counter()
        rows = det.predict(img, s.width, s.height, prompts)
        torch.cuda.synchronize(); dt = time.perf_counter() - st
        dets = [{"detection_id": f"{s.record_id}:{det.name}:{j:04d}", "class_id": p.class_id, "label": p.label,
                 "confidence": sc, "bbox_xyxy": list(b), "raw_phrase": p.text} for j, (p, sc, b) in enumerate(rows)]
        fn = f"{k + 1:05d}.json"
        (a.output / fn).write_text(json.dumps({**meta, "record_id": s.record_id, "latency_seconds": dt,
                                               "image_id": s.image_id, "image_width": s.width,
                                               "image_height": s.height, "detector_name": det.name,
                                               "detections": dets, "masks": []}) + "\n")
        items.append({"record_id": s.record_id, "image_id": s.image_id, "json": fn, "preview": None,
                      "boxes": len(dets), "masks": 0, "latency_seconds": dt, "warmup": k < a.warmup})
        if k == 0 or (k + 1) % 50 == 0 or k + 1 == len(samples):
            print(f"{det.name} {a.mode} {k + 1}/{len(samples)} {len(dets)} boxes {dt * 1000:.0f} ms", flush=True)
    meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    meta["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    (a.output / "summary.json").write_text(json.dumps({**meta, "items": items, "count": len(items),
                                                       "boxes": sum(i["boxes"] for i in items), "masks": 0}) + "\n")


if __name__ == "__main__":
    main()
