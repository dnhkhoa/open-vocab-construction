"""COCO bbox evaluation of saved runs with the project's own GT validation and row builder.

Two protocols on the SAME GT file and predictions:
  standard      : src.evaluate semantics (all 329 images count for every class).
  source_aware  : a class is evaluated only on images whose source dataset annotates that class
                  at all (LVIS-style federated idea). Predictions of that class on other images
                  are ignored instead of counted as false positives. GT is untouched.
Score cutoffs are applied by filtering rows before COCOeval.
"""
import argparse, json, sys, csv, collections
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.config import load_prompts  # noqa: E402
from src.evaluate import validate_gt, result_rows  # noqa: E402


def coco_eval(doc, images, annotations, rows, cat_ids, img_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with redirect_stdout(StringIO()):
        gt = COCO(); gt.dataset = {**doc, "images": list(images.values()), "annotations": annotations}
        gt.createIndex()
        if rows:
            dt = gt.loadRes(rows)
        else:
            dt = COCO(); dt.dataset = {"images": list(images.values()), "categories": doc["categories"],
                                       "annotations": []}; dt.createIndex()
        ev = COCOeval(gt, dt, "bbox"); ev.params.catIds = cat_ids
        if img_ids is not None: ev.params.imgIds = sorted(img_ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev


def per_cat(ev, k):
    pr = ev.eval["precision"][:, :, k, 0, -1]
    valid, ap50 = pr[pr >= 0], pr[0][pr[0] >= 0]
    sm = ev.eval["precision"][:, :, k, 1, -1]; sm = sm[sm >= 0]
    return (float(ap50.mean()) if ap50.size else None, float(valid.mean()) if valid.size else None,
            float(sm.mean()) if sm.size else None)


def evaluate(gt_path, dataset, run, cutoff=None):
    doc = json.loads(gt_path.read_text())
    summary = json.loads((run / "summary.json").read_text())
    allowed = {p.class_id: p.label for p in load_prompts("v3").entries}
    images, annotations = validate_gt(doc, "bbox", allowed)
    rows = result_rows(run, summary, images, "bbox", allowed)
    if cutoff is not None:
        rows = [r for r in rows if r["score"] >= cutoff]
    support = sorted({a["category_id"] for a in annotations if not a.get("iscrowd", 0)})
    gtc = collections.Counter(a["category_id"] for a in annotations)
    # standard
    ev = coco_eval(doc, images, annotations, rows, support)
    out = {"run": str(run), "cutoff": cutoff, "boxes": len(rows), "standard": {
        "AP50": float(ev.stats[1]), "AP50_95": float(ev.stats[0]), "AP_small": float(ev.stats[3]), "per_class": {}}}
    for k, c in enumerate(support):
        a50, a, s = per_cat(ev, k)
        out["standard"]["per_class"][allowed[c]] = {"gt": gtc[c], "AP50": a50, "AP50_95": a, "AP_small": s}
    # source-aware: per class restricted image set
    scope = collections.defaultdict(set)
    for sp in ("train",):  # scope from TRAIN metadata only
        d = json.loads((dataset / f"annotations/instances_{sp}.json").read_text())
        src = {i["id"]: i["source"] for i in d["images"]}
        for an in d["annotations"]:
            scope[src[an["image_id"]]].add(an["category_id"])
    pc, a50s, as_ = {}, [], []
    for c in support:
        imgs = {i for i, im in images.items() if c in scope[im["source"]]}
        r = [x for x in rows if x["category_id"] == c and x["image_id"] in imgs]
        ev = coco_eval(doc, images, annotations, r, [c], imgs)
        a50, a, s = per_cat(ev, 0)
        pc[allowed[c]] = {"gt": gtc[c], "images": len(imgs), "AP50": a50, "AP50_95": a, "AP_small": s}
        a50s.append(a50); as_.append(a)
    out["source_aware"] = {"AP50": float(np.mean(a50s)), "AP50_95": float(np.mean(as_)), "per_class": pc}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="name=path[=cutoff]")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    gt = a.dataset / ("annotations/instances_" + __import__("os").environ["EVAL_SPLIT"] + ".json")
    res = {}
    for spec in a.run:
        parts = spec.split("=")
        name, path = parts[0], Path(parts[1])
        cut = float(parts[2]) if len(parts) > 2 else None
        res[name] = evaluate(gt, a.dataset, path, cut)
        s, f = res[name]["standard"], res[name]["source_aware"]
        print(f"{name:28s} boxes={res[name]['boxes']:6d} std AP50={s['AP50']*100:6.2f} AP={s['AP50_95']*100:6.2f} "
              f"APs={s['AP_small']*100:5.2f} | src-aware AP50={f['AP50']*100:6.2f} AP={f['AP50_95']*100:6.2f}", flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise SystemExit("refusing to overwrite " + str(a.output))
    a.output.write_text(json.dumps(res, indent=1))
    with open(a.output.with_suffix(".per_class.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "protocol", "class", "gt", "AP50", "AP50_95", "AP_small"])
        for n, r in res.items():
            for prot in ("standard", "source_aware"):
                for c, v in r[prot]["per_class"].items():
                    w.writerow([n, prot, c, v["gt"], v["AP50"], v["AP50_95"], v["AP_small"]])


if __name__ == "__main__":
    main()
