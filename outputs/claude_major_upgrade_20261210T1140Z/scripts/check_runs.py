"""Integrity checks for saved val runs + token-span check of the joint prompt.
Checks: exactly one JSON per GT image, matching image_id/record_id/size, only the 13 v3 classes with
matching labels, finite scores in [floor,1], bbox inside the original image and non-degenerate,
unique detection ids, recorded repo/revision/precision/prompt mode."""
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from src.config import load_prompts

ds = Path(sys.argv[1]); runs = sys.argv[2:]
val = json.loads((ds / "annotations/instances_val.json").read_text()); imgs = {i["id"]: i for i in val["images"]}
prompts = {p.class_id: p.label for p in load_prompts("v3").entries}
report = {}
for spec in runs:
    name, path = spec.split("="); run = Path(path)
    s = json.loads((run / "summary.json").read_text()); cfg = s["detector_config"]
    floor = cfg.get("box_floor", cfg.get("confidence"))
    errs, seen, ids, nbox = [], set(), set(), 0
    for it in s["items"]:
        f = json.loads((run / it["json"]).read_text()); iid = f["image_id"]
        if iid in seen: errs.append(f"dup image {iid}")
        seen.add(iid); im = imgs.get(iid)
        if im is None: errs.append(f"unknown image {iid}"); continue
        if (f["image_width"], f["image_height"]) != (im["width"], im["height"]): errs.append(f"size {iid}")
        if f["record_id"] != im["record_id"]: errs.append(f"record {iid}")
        for d in f["detections"]:
            nbox += 1; x1, y1, x2, y2 = d["bbox_xyxy"]
            if d["class_id"] not in prompts or prompts[d["class_id"]] != d["label"]: errs.append(f"class {iid}")
            if not (math.isfinite(d["confidence"]) and floor - 1e-9 <= d["confidence"] <= 1): errs.append(f"score {iid}")
            if not (0 <= x1 < x2 <= im["width"] and 0 <= y1 < y2 <= im["height"]): errs.append(f"box {iid}")
            if d["detection_id"] in ids: errs.append(f"dup det {iid}")
            ids.add(d["detection_id"])
    missing = set(imgs) - seen
    report[name] = {"items": len(s["items"]), "missing_images": len(missing), "boxes": nbox, "errors": len(errs),
                    "first_errors": errs[:5],                     "repo": cfg.get("repo", cfg.get("checkpoint")), "revision": cfg.get("revision", cfg.get("sha256")),
                    "precision": s.get("precision"), "prompt_mode": cfg.get("prompt_mode"), "floor": floor}
    print(name, json.dumps(report[name]))
# token spans of the joint v3 prompt, as the adapter computes them
from transformers import AutoProcessor
tok = AutoProcessor.from_pretrained("iSEE-Laboratory/llmdet_base", revision="3537869413e7dca01cfd86d6ab10553b72e4fe29",
                                    cache_dir=str(ROOT / ".cache/hf_claude_upgrade"), local_files_only=True).tokenizer
text, spans = "", []
for p in load_prompts("v3").entries:
    st = len(text); text += p.text.lower().rstrip("."); spans.append((p.label, st, len(text))); text += ". "
enc = tok(text.strip(), return_offsets_mapping=True); toks = tok.convert_ids_to_tokens(enc["input_ids"])
span_report = {}
for label, a, b in spans:
    idx = [i for i, (x, y) in enumerate(enc["offset_mapping"]) if y > x and x >= a and y <= b]
    span_report[label] = [toks[i] for i in idx]
    print(f"{label:12s} -> {' '.join(toks[i] for i in idx)}")
print("prompt token count", len(toks))
report["joint_prompt_token_spans"] = span_report; report["joint_prompt_token_count"] = len(toks)
Path(sys.argv[1]).parent  # noqa
out = ROOT / "outputs/claude_major_upgrade_20261210T1140Z/eval/run_integrity.json"
if out.exists(): raise SystemExit("exists")
out.write_text(json.dumps(report, indent=1))
