"""no_vest per person: torso-crop hi-vis classifier (CLIP ViT-B/32 image features + logistic regression).

train : TRAIN split only. Crops come from GT person boxes (GT is allowed for building training data),
        torso band from the train geometry, plus one jittered copy per person so the classifier sees the
        box noise of predicted persons. 20% of train groups (hash of group_id) are held out to calibrate
        the two thresholds, with targets fixed BEFORE looking at val:
          hi = lowest p with precision(has vest) >= 0.95 on held-out
          lo = highest p with precision(no vest) >= 0.90 on held-out
apply : VAL, runtime path. Crops come ONLY from PREDICTED person boxes of a saved detector run.
        GT is used only to score, with the same scorer as person_state_v2.
Fusion variants (all pre-declared; insufficient is never an alert):
  V0 detector only (person_state_v2, unchanged)
  V1 crop decides when the detector has no confident vest: p>=hi has, p<=lo missing, else insufficient
  V2 detector missing kept unless the crop says vest (p>=hi -> has); weak/insufficient-by-score resolved by crop
  V3 V2 + conflict check: detector has_ppe with evidence < 0.5 but crop p<=lo -> insufficient (review)
  V4 EXPLORATORY, added after seeing V0-V3 on val: like V3 but the conflict goes to missing_candidate
     instead of review. Needs confirmation on an independent reviewed set before any use.
Shared-box, small and occluded persons stay insufficient in every variant.
"""
import argparse, hashlib, json, sys, collections
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import person_state_v2 as ps  # noqa: E402
from PIL import Image  # noqa: E402
from src.dataset import safe_path  # noqa: E402

LABELLED = {"css", "construction_ppe"}
ZS_TEXT = ["a photo of a worker wearing a high-visibility reflective safety vest",
           "a photo of a worker wearing ordinary clothes without a safety vest"]


def gt_vest_states(doc):
    """Per GT person: has_ppe / missing / unknown / ambiguous, same rule as person_state_v2.score_states."""
    spec = ps.PPE["vest"]; gts = ps.gt_boxes(doc); out = {}
    for iid, G in gts.items():
        gp = [b for c, b in G if c == 0]; owners = {}
        for k, (c, x) in enumerate(G):
            if c in (spec["pos"], spec["neg"]):
                owners[k] = [gi for gi, b in enumerate(gp) if ps.inter(x, b) / max(ps.area(x), 1e-9) >= .5]
        st = []
        for gi, b in enumerate(gp):
            mine = [k for k, o in owners.items() if gi in o]
            if any(len(owners[k]) > 1 for k in mine): st.append((b, "ambiguous")); continue
            ks = {G[k][0] for k in mine}
            st.append((b, "has_ppe" if ks == {spec["pos"]} else "missing" if ks == {spec["neg"]} else "unknown"))
        out[iid] = st
    return out


def torso_crop(img, person, rel, pad=0.10):
    r = ps.region(person, rel); w, h = r[2] - r[0], r[3] - r[1]
    box = [max(0, r[0] - pad * w), max(0, r[1] - pad * h), min(img.width, r[2] + pad * w), min(img.height, r[3] + pad * h)]
    if box[2] - box[0] < 2 or box[3] - box[1] < 2: return None
    return img.crop(tuple(int(round(v)) for v in box))


class Clip:
    def __init__(self, device):
        import clip
        self.clip, self.device = clip, device
        self.model, self.pre = clip.load("ViT-B/32", device=device, download_root="/root/.cache/clip")
        self.model.eval()

    @torch.no_grad()
    def embed(self, crops, bs=256):
        out = []
        for i in range(0, len(crops), bs):
            x = torch.stack([self.pre(c) for c in crops[i:i + bs]]).to(self.device)
            f = self.model.encode_image(x).float(); out.append(torch.nn.functional.normalize(f, dim=-1).cpu())
        return torch.cat(out) if out else torch.zeros(0, 512)

    @torch.no_grad()
    def text(self, texts):
        t = self.model.encode_text(self.clip.tokenize(texts).to(self.device)).float()
        return torch.nn.functional.normalize(t, dim=-1).cpu()


def fit_logreg(X, y, wd=1e-3, steps=2000):
    torch.manual_seed(0)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    pos = y.mean().item(); weight = torch.where(y > .5, .5 / pos, .5 / (1 - pos))
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(X @ w * 10 + b, y, weight=weight)
                + wd * (w ** 2).sum())
        loss.backward(); return loss
    opt.step(closure)
    return w.detach(), b.detach()


def thresholds(p, y):
    order = np.unique(np.round(p, 4)); hi = lo = None
    for t in order:  # lowest t with precision(has) >= .95 and at least 20 kept
        k = p >= t
        if k.sum() >= 20 and y[k].mean() >= .95: hi = float(t); break
    for t in order[::-1]:  # highest t with precision(no vest) >= .90 and at least 20 kept
        k = p <= t
        if k.sum() >= 20 and (1 - y[k]).mean() >= .90: lo = float(t); break
    return hi, lo


def auc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_train(a):
    doc = json.loads((a.dataset / "annotations/instances_train.json").read_text(encoding="utf-8"))
    geo = ps.learn_geometry(doc); rel = geo["torso"]["rel_xyxy"]
    imgs = {i["id"]: i for i in doc["images"]}; S = gt_vest_states(doc)
    rng = np.random.default_rng(0); crops, ys, held, meta = [], [], [], []
    for iid, rows in S.items():
        im = imgs[iid]
        if im["source"] not in LABELLED or (im.get("status") or "").lower() == "quarantine": continue
        keep = [(b, s) for b, s in rows if s in ("has_ppe", "missing") and b[3] - b[1] >= 24]
        if not keep: continue
        h = int(hashlib.sha256(str(im.get("group_id", im["record_id"])).encode()).hexdigest(), 16) % 5 == 0
        img = Image.open(safe_path(a.dataset, im["file_name"])).convert("RGB")
        for b, s in keep:
            w, hh = b[2] - b[0], b[3] - b[1]
            jit = [b[0] + rng.uniform(-.05, .05) * w, b[1] + rng.uniform(-.05, .05) * hh,
                   b[2] + rng.uniform(-.05, .05) * w, b[3] + rng.uniform(-.05, .05) * hh]
            for bb, tag in ((b, "orig"), (jit, "jit")):
                if h and tag == "jit": continue  # held-out: one crop per person
                c = torso_crop(img, bb, rel)
                if c is None: continue
                crops.append(c); ys.append(1.0 if s == "has_ppe" else 0.0); held.append(h)
                meta.append({"record_id": im["record_id"], "tag": tag})
    model = Clip(a.device)
    X = model.embed(crops); y = torch.tensor(ys); H = torch.tensor(held)
    w, b = fit_logreg(X[~H], y[~H])
    p_h = torch.sigmoid(X[H] @ w * 10 + b).numpy(); y_h = y[H].numpy()
    hi, lo = thresholds(p_h, y_h)
    T = model.text(ZS_TEXT); zs = (X[H] @ T.T * 100).softmax(-1)[:, 0].numpy()
    rep = {"train_crops": int((~H).sum()), "heldout_persons": int(H.sum()),
           "class_balance_train_has_vest": float(y[~H].mean()), "class_balance_heldout_has_vest": float(y_h.mean()),
           "heldout_auc_logreg": auc(p_h, y_h), "heldout_auc_clip_zero_shot": auc(zs, y_h),
           "heldout_acc_at_0.5": float(((p_h >= .5) == (y_h > .5)).mean()),
           "hi": hi, "lo": lo, "torso_rel_xyxy": rel, "pad": 0.10, "clip": "ViT-B/32 (openai, local cache)",
           "zero_shot_text": ZS_TEXT, "threshold_targets": "hi: precision(has)>=0.95; lo: precision(no vest)>=0.90"}
    for name, t, cmp in (("hi", hi, lambda p, t: p >= t), ("lo", lo, lambda p, t: p <= t)):
        if t is not None:
            k = cmp(p_h, t); rep[f"heldout_share_{name}"] = float(k.mean())
    a.out.mkdir(parents=True, exist_ok=False)
    torch.save({"w": w, "b": b, "scale": 10.0, "hi": hi, "lo": lo, "rel": rel, "pad": 0.10}, a.out / "vest_crop_head.pt")
    (a.out / "train_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def fuse(d, p, hi, lo, variant):
    st = d["state"]
    if variant == "V0" or p is None: return st
    if d["shared_box_score"] > 0 and st == "insufficient_evidence" and d["case"] == "shared_ppe_box": return st
    if not d["assessable"]: return "insufficient_evidence" if st != "has_ppe" else st
    if variant == "V1":
        if st == "has_ppe": return st
        return "has_ppe" if p >= hi else "missing" if p <= lo else "insufficient_evidence"
    if st == "missing":
        return "has_ppe" if p >= hi else "missing"
    if st == "insufficient_evidence":
        return "has_ppe" if p >= hi else "missing" if p <= lo else st
    if variant in ("V3", "V4") and st == "has_ppe" and d["evidence"] < .5 and p <= lo:
        return "insufficient_evidence" if variant == "V3" else "missing"
    return st


def cmd_apply(a):
    head = torch.load(a.head / "vest_crop_head.pt"); hi, lo = head["hi"], head["lo"]
    val = json.loads((a.dataset / ("annotations/instances_" + __import__("os").environ["EVAL_SPLIT"] + ".json")).read_text(encoding="utf-8"))
    train = json.loads((a.dataset / "annotations/instances_train.json").read_text(encoding="utf-8"))
    geo = ps.learn_geometry(train); images = {i["id"]: i for i in val["images"]}
    gts = ps.gt_boxes(val); preds = ps.load_run(a.run)
    cfg = {"s_person": .35, "floor": .20, "t_pos": .35, "t_neg": .20, "h_min": 48, "max_cover": .5, "min_overlap": .3}
    model = Clip(a.device)
    S = {i: ps.infer_states(preds.get(i, []), geo, cfg, "vest") for i in images}
    probs = {}
    for iid, states in S.items():
        if not states: continue
        img = Image.open(safe_path(a.dataset, images[iid]["file_name"])).convert("RGB")
        crops = [torso_crop(img, d["person_xyxy"], head["rel"], head["pad"]) for d in states]
        ok = [k for k, c in enumerate(crops) if c is not None]
        X = model.embed([crops[k] for k in ok])
        pr = torch.sigmoid(X @ head["w"] * head["scale"] + head["b"]).tolist()
        probs[iid] = {k: pr[n] for n, k in enumerate(ok)}
    a.out.mkdir(parents=True, exist_ok=False)
    report = {"run": str(a.run), "head": str(a.head), "hi": hi, "lo": lo, "config": cfg, "results": {}}
    for v in ("V0", "V1", "V2", "V3", "V4"):
        SV = {iid: [{**d, "state": fuse(d, probs.get(iid, {}).get(k), hi, lo, v), "p_vest_crop": probs.get(iid, {}).get(k)}
                    for k, d in enumerate(st)] for iid, st in S.items()}
        m, rows = ps.score_states(SV, gts, images, "vest", LABELLED)
        report["results"][v] = m
        with open(a.out / f"rows_{v}.json", "w") as fh: json.dump(rows, fh)
        (a.out / f"states_{v}.json").write_text(json.dumps({str(k): x for k, x in SV.items()}))
        print(v, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items() if k not in ("by_case", "confusion")})
    (a.out / "vest_crop_report.json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--dataset", type=Path, required=True); t.add_argument("--out", type=Path, required=True)
    t.add_argument("--device", default="cpu")
    p = sub.add_parser("apply"); p.add_argument("--dataset", type=Path, required=True); p.add_argument("--run", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True); p.add_argument("--out", type=Path, required=True); p.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(32)
    cmd_train(a) if a.cmd == "train" else cmd_apply(a)


if __name__ == "__main__":
    main()
