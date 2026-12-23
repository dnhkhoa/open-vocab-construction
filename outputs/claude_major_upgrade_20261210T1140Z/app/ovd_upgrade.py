"""Optional upgrade adapters (do not replace the defaults in src/).

- HFGroundedDetector: any pinned Grounding-DINO-family checkpoint (grounding-dino-base,
  MM-Grounding-DINO, LLMDet) behind the project's Detector protocol (original-pixel XYXY).
- person_ppe_states: per-person has_ppe / missing / insufficient_evidence from POSITIVE PPE
  evidence. Region geometry was estimated on the TRAIN split (person_geometry.json).
"""
import json
import os
from pathlib import Path

from src.contracts import build_result, normalized_cxcywh_to_xyxy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / ".cache/hf_claude_upgrade"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

CONFIG = json.loads((HERE / "upgrade_config.json").read_text(encoding="utf-8"))


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class HFGroundedDetector:
    def __init__(self, device, key, floor=None, dtype=None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        spec = CONFIG["detectors"][key]
        self.torch = torch
        self.device = device
        self.floor = spec["box_floor"] if floor is None else floor
        self.mode = spec["prompt_mode"]
        dtype = dtype or spec["precision"]
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16}[dtype]
        if spec.get("local_dir"):
            # fine-tuned checkpoint inside this run: pinned by the SHA-256 of its weights file
            source = ROOT / spec["local_dir"]
            digest = _sha256(source / "model.safetensors")
            if digest != spec["sha256"]:
                raise ValueError(f"{key}: checkpoint SHA-256 {digest} does not match the pinned value")
            kw = dict(local_files_only=True)
            revision = f"local sha256:{digest}"
        else:
            source = spec["repo"]
            kw = dict(revision=spec["revision"], cache_dir=str(CACHE), local_files_only=True)
            revision = spec["revision"]
        self.processor = AutoProcessor.from_pretrained(str(source), **kw)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(source), use_safetensors=True, **kw).to(device).eval()
        self.name = key
        self.metadata = {"repo": spec["repo"], "revision": revision, "box_floor": self.floor,
                         "prompt_mode": self.mode, "precision": dtype, "nms": None,
                         "class_assignment": "argmax over max-token sigmoid per phrase"}

    def _encode(self, phrases):
        text, spans = "", []
        for p in phrases:
            s = len(text); text += p.lower().rstrip("."); spans.append((s, len(text))); text += ". "
        enc = self.processor.tokenizer(text.strip(), return_tensors="pt", return_offsets_mapping=True)
        off = enc.pop("offset_mapping")[0].tolist()
        return enc, [[i for i, (a, b) in enumerate(off) if b > a and a >= s and b <= e] for s, e in spans]

    def predict(self, sample, image, prompts):
        torch = self.torch
        pixels = self.processor.image_processor(image, return_tensors="pt").to(self.device)
        entries = list(prompts.entries)
        groups = [[p] for p in entries] if self.mode == "per_phrase" else [entries]
        rows = []
        # fp16 = autocast on an fp32 model (casting the whole model fails in the text branch)
        amp = torch.autocast("cuda", dtype=torch.float16, enabled=self.dtype == torch.float16)
        with torch.inference_mode(), amp:
            for group in groups:
                enc, token_sets = self._encode([p.text for p in group])
                out = self.model(**pixels, **enc.to(self.device))
                prob = out.logits[0].float().sigmoid()
                cls = torch.stack([prob[:, t].amax(dim=-1) for t in token_sets], dim=-1)
                score, idx = cls.max(dim=-1)
                keep = score > self.floor
                for s, i, b in zip(score[keep].tolist(), idx[keep].tolist(), out.pred_boxes[0].float()[keep].tolist()):
                    xyxy = normalized_cxcywh_to_xyxy(b, sample.width, sample.height)
                    if xyxy is not None:
                        rows.append((group[i], s, xyxy, group[i].text))
        return build_result(sample, self.name, rows)


# ---------------- per-person PPE state ----------------
GEOMETRY = json.loads((HERE / "person_geometry.json").read_text(encoding="utf-8"))
PPE = {"hardhat": {"pos": "hardhat", "neg": "no_hardhat", "region": "head"},
       "vest": {"pos": "vest", "neg": "no_vest", "region": "torso"}}


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def _iou(a, b):
    i = _inter(a, b); return i / (_area(a) + _area(b) - i + 1e-9)


def person_ppe_states(detections, cfg=None):
    """detections: iterable of DetectionRecord (all boxes >= the collection floor)."""
    cfg = {**CONFIG["person_state"], **(cfg or {})}
    persons = []
    for d in sorted((d for d in detections if d.label == "person" and d.confidence >= cfg["s_person"]),
                    key=lambda d: -d.confidence):
        if all(_iou(d.bbox_xyxy, p.bbox_xyxy) < .6 for p in persons):
            persons.append(d)
    out = [{"person_id": p.detection_id, "person_score": p.confidence, "bbox_xyxy": list(p.bbox_xyxy),
            "height_px": p.bbox_xyxy[3] - p.bbox_xyxy[1]} for p in persons]
    for name, spec in PPE.items():
        rel = GEOMETRY[spec["region"]]["rel_xyxy"]
        regions = []
        for p in persons:
            x1, y1, x2, y2 = p.bbox_xyxy; w, h = x2 - x1, y2 - y1
            regions.append([x1 + rel[0] * w, y1 + rel[1] * h, x1 + rel[2] * w, y1 + rel[3] * h])
        best = [(0.0, None)] * len(persons)
        shared = [(0.0, None)] * len(persons)
        negbest = [(0.0, None)] * len(persons)
        for d in detections:
            if d.label not in (spec["pos"], spec["neg"]) or d.confidence < cfg["floor"] or not regions:
                continue
            frac = [_inter(d.bbox_xyxy, r) / max(_area(d.bbox_xyxy), 1e-9) for r in regions]
            hits = [j for j, f in enumerate(frac) if f >= cfg["min_overlap"]]
            if d.label == spec["neg"]:   # no_* box: never sets the state, only ranks a missing candidate
                if hits:
                    j = max(hits, key=lambda k: frac[k])
                    if d.confidence > negbest[j][0]: negbest[j] = (d.confidence, d.detection_id)
                continue
            if len(hits) > 1:            # one PPE box inside two people's regions: owner unclear
                for j in hits:
                    if d.confidence > shared[j][0]: shared[j] = (d.confidence, d.detection_id)
            elif hits and d.confidence > best[hits[0]][0]:
                best[hits[0]] = (d.confidence, d.detection_id)
        for j, (p, r) in enumerate(zip(persons, regions)):
            cover = max([_inter(r, q.bbox_xyxy) / max(_area(r), 1e-9) for k, q in enumerate(persons)
                         if k != j and q.bbox_xyxy[3] > p.bbox_xyxy[3]], default=0.0)
            assessable = out[j]["height_px"] >= cfg["h_min"] and cover < cfg["max_cover"]
            ev, evid = best[j]
            if ev >= cfg["t_pos"]:
                state, why = "has_ppe", f"{spec['pos']} box {ev:.2f} on {spec['region']}"
            elif shared[j][0] >= cfg["t_neg"]:
                state, why = "insufficient_evidence", f"{spec['pos']} box {shared[j][0]:.2f} shared with another person"
                evid = shared[j][1]
            elif ev < cfg["t_neg"] and assessable:
                state = "missing_candidate"
                why = f"no {spec['pos']} box >= {cfg['t_neg']} on a visible {spec['region']}; needs human confirmation"
            else:
                reasons = []
                if ev >= cfg["t_neg"]: reasons.append(f"weak {spec['pos']} score {ev:.2f}")
                if out[j]["height_px"] < cfg["h_min"]: reasons.append("person too small")
                if cover >= cfg["max_cover"]: reasons.append("region occluded by another person")
                state, why = "insufficient_evidence", "; ".join(reasons)
            out[j][name] = {"state": state, "evidence_score": ev, "evidence_id": evid, "reason": why,
                            "region_xyxy": r, "occlusion": round(cover, 3), "assessable": assessable,
                            "shared_score": shared[j][0], "no_box_score": negbest[j][0], "no_box_id": negbest[j][1]}
    return set_priority(out, cfg)


def set_priority(states, cfg=None):
    """Rank missing candidates for the reviewer: 'high' when a no_* box (>= display 0.35) also lies on the
    region. Observed on val with the fine-tuned detector (exploratory): hardhat 75/78 high-priority
    candidates were real, vest 83/87. It changes no state; every candidate still needs confirmation."""
    t = (cfg or CONFIG["person_state"]).get("priority_no_box", .35)
    for p in states:
        for name in PPE:
            v = p.get(name)
            if v is not None:
                v["priority"] = (("high" if v.get("no_box_score", 0) >= t else "normal")
                                 if v["state"] == "missing_candidate" else None)
    return states


class VestCropCheck:
    """Second opinion for the vest state from a torso crop of a PREDICTED person box.

    CLIP ViT-B/32 image features + logistic head trained on TRAIN torso crops (scripts/vest_crop.py).
    Rule V3 (pre-declared): the crop resolves weak or missing detector evidence, and a conflict
    (detector vest < 0.5 but crop says no vest) goes to review. It never flags small, occluded or
    shared-box persons, and its output is still only a candidate for human confirmation."""

    def __init__(self, device):
        import torch
        import clip
        spec = CONFIG["vest_crop"]
        path = HERE.parent / spec["head"]
        digest = _sha256(path)
        if digest != spec["sha256"]:
            raise ValueError(f"vest crop head SHA-256 {digest} does not match the pinned value")
        self.torch, self.device = torch, device
        self.head = torch.load(path, map_location="cpu")
        self.model, self.pre = clip.load("ViT-B/32", device=device, download_root=spec["clip_cache"])
        self.model.eval()
        self.metadata = {"head": spec["head"], "head_sha256": digest, "clip": "ViT-B/32", "rule": "V3",
                         "hi": self.head["hi"], "lo": self.head["lo"]}

    def crops(self, image, states):
        rel, pad = self.head["rel"], self.head["pad"]
        out = []
        for p in states:
            x1, y1, x2, y2 = p["bbox_xyxy"]; w, h = x2 - x1, y2 - y1
            r = [x1 + rel[0] * w, y1 + rel[1] * h, x1 + rel[2] * w, y1 + rel[3] * h]
            rw, rh = r[2] - r[0], r[3] - r[1]
            box = [max(0, r[0] - pad * rw), max(0, r[1] - pad * rh), min(image.width, r[2] + pad * rw),
                   min(image.height, r[3] + pad * rh)]
            out.append(None if box[2] - box[0] < 2 or box[3] - box[1] < 2
                       else image.crop(tuple(int(round(v)) for v in box)))
        return out

    def probabilities(self, image, states):
        torch = self.torch
        crops = self.crops(image, states)
        ok = [k for k, c in enumerate(crops) if c is not None]
        probs = [None] * len(states)
        if not ok:
            return probs
        with torch.inference_mode():
            x = torch.stack([self.pre(crops[k]) for k in ok]).to(self.device)
            f = torch.nn.functional.normalize(self.model.encode_image(x).float(), dim=-1).cpu()
            p = torch.sigmoid(f @ self.head["w"] * self.head["scale"] + self.head["b"]).tolist()
        for n, k in enumerate(ok):
            probs[k] = p[n]
        return probs

    def apply(self, image, states):
        hi, lo = self.head["hi"], self.head["lo"]
        for person, p in zip(states, self.probabilities(image, states)):
            v = person["vest"]; v["crop_p_vest"] = p; st = v["state"]
            if p is None or not v["assessable"] or (st == "insufficient_evidence" and v["shared_score"] > 0
                                                     and v["evidence_score"] < CONFIG["person_state"]["t_pos"]
                                                     and "shared" in v["reason"]):
                continue
            if st == "missing_candidate" and p >= hi:
                v.update(state="has_ppe", reason=f"no vest box, but torso crop classifier p={p:.2f} >= {hi:.2f}")
            elif st == "insufficient_evidence" and p >= hi:
                v.update(state="has_ppe", reason=f"{v['reason']}; torso crop classifier p={p:.2f} >= {hi:.2f}")
            elif st == "insufficient_evidence" and p <= lo:
                v.update(state="missing_candidate",
                         reason=f"{v['reason']}; torso crop classifier p={p:.2f} <= {lo:.2f}; needs human confirmation")
            elif st == "has_ppe" and v["evidence_score"] < .5 and p <= lo:
                v.update(state="insufficient_evidence",
                         reason=f"conflict: vest box {v['evidence_score']:.2f} but torso crop classifier p={p:.2f} <= {lo:.2f}")
            elif st == "missing_candidate":
                v["reason"] += f"; torso crop classifier p={p:.2f} agrees or is unsure"
        return states
