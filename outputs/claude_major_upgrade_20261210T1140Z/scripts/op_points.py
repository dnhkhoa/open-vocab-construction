"""Operating points on val: micro precision/recall/F1 at IoU 0.5 (greedy by score, per class) for
several display cutoffs, under standard and source-aware scopes. Saved runs only."""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_errors import iou_matrix, EVAL, load_run

ds, out = Path(sys.argv[1]), Path(sys.argv[2]); runs = sys.argv[3:]
val = json.loads((ds / "annotations/instances_val.json").read_text()); images = {i["id"]: i for i in val["images"]}
scope = collections.defaultdict(set)
for sp in ("train",):  # scope from TRAIN metadata only
    d = json.loads((ds / f"annotations/instances_{sp}.json").read_text()); src = {i["id"]: i["source"] for i in d["images"]}
    for a in d["annotations"]: scope[src[a["image_id"]]].add(a["category_id"])
gts = collections.defaultdict(list)
for a in val["annotations"]:
    if a["category_id"] in EVAL:
        x, y, w, h = a["bbox"]; gts[a["image_id"]].append((a["category_id"], [x, y, x + w, y + h]))
res = {}
for spec in runs:
    name, path = spec.split("=")
    _, preds = load_run(Path(path)); res[name] = {}
    for cut in (.20, .25, .30, .35, .40, .45, .50):
        for prot in ("standard", "source_aware"):
            tp = fp = ngt = 0
            for iid, im in images.items():
                for c in EVAL:
                    if prot == "source_aware" and c not in scope[im["source"]]: continue
                    G = [b for k, b in gts[iid] if k == c]
                    P = sorted([p for p in preds.get(iid, []) if p[0] == c and p[1] >= cut], key=lambda p: -p[1])
                    ngt += len(G); M = iou_matrix([p[2] for p in P], G); used = set()
                    for i in range(len(P)):
                        j = max((j for j in range(len(G)) if j not in used), key=lambda j: M[i, j], default=None)
                        if j is not None and M[i, j] >= .5: used.add(j); tp += 1
                        else: fp += 1
            p = tp / max(1, tp + fp); r = tp / max(1, ngt)
            res[name][f"{cut:.2f}|{prot}"] = {"precision": p, "recall": r, "F1": 2 * p * r / max(1e-9, p + r),
                                             "fp_per_image": fp / len(images)}
        s = res[name][f"{cut:.2f}|standard"]; f = res[name][f"{cut:.2f}|source_aware"]
        print(f"{name:22s} cut={cut:.2f} std P={s['precision']:.3f} R={s['recall']:.3f} F1={s['F1']:.3f} | src P={f['precision']:.3f} R={f['recall']:.3f} F1={f['F1']:.3f}")
out.write_text(json.dumps(res, indent=1))
