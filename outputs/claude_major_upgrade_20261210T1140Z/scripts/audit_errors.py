"""Phase 1A audit: classify every val GT and every displayed prediction from SAVED runs.

No inference. Inputs are the frozen val COCO GT and saved prediction runs.
Writes CSV/JSON into --output (must be new).
"""
import argparse, csv, json, collections, statistics
from pathlib import Path
import numpy as np

NAMES = {0:"person",1:"hardhat",2:"no_hardhat",3:"vest",4:"no_vest",5:"mask",6:"no_mask",7:"gloves",
         8:"no_gloves",9:"boots",10:"no_boots",11:"goggles",12:"no_goggle",13:"safety_cone",14:"machinery",15:"vehicle"}
EVAL = [0,1,2,3,4,5,6,7,9,11,13,14,15]


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float); b = np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def inter_over_first(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def load_run(run):
    s = json.loads((run / "summary.json").read_text())
    out = {}
    for it in s["items"]:
        f = json.loads((run / it["json"]).read_text())
        out[it["image_id"]] = [(d["class_id"], d["confidence"], d["bbox_xyxy"]) for d in f["detections"]]
    return s, out


def size_bucket(area):
    return "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="name=path=display_threshold")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    gtdoc = json.loads((a.dataset / "annotations/instances_val.json").read_text())
    images = {i["id"]: i for i in gtdoc["images"]}
    # source label scope from all splits (which classes each source annotates at all)
    scope = collections.defaultdict(set)
    for sp in ("train", "val", "test"):
        d = json.loads((a.dataset / f"annotations/instances_{sp}.json").read_text())
        src = {i["id"]: i["source"] for i in d["images"]}
        for an in d["annotations"]:
            scope[src[an["image_id"]]].add(an["category_id"])
    scope = {k: sorted(v) for k, v in scope.items()}
    (a.output / "source_label_scope.json").write_text(json.dumps(
        {k: [NAMES[c] for c in v] for k, v in scope.items()}, indent=1))
    gts = collections.defaultdict(list)
    for an in gtdoc["annotations"]:
        x, y, w, h = an["bbox"]
        gts[an["image_id"]].append((an["id"], an["category_id"], [x, y, x + w, y + h], an["area"]))

    # ---- label geometry / consistency (GT only) ----
    geo = collections.defaultdict(list)
    cover = collections.Counter()
    for iid, rows in gts.items():
        src = images[iid]["source"]
        persons = [r for r in rows if r[1] == 0]
        for r in rows:
            if r[1] in (3, 4, 1, 2):
                best = max(persons, key=lambda p: inter_over_first(r[2], p[2]), default=None)
                if best is None or inter_over_first(r[2], best[2]) < 0.5:
                    geo[(src, NAMES[r[1]], "no_person_overlap")].append(1); continue
                pb = best[2]; ph = pb[3] - pb[1]; pw = pb[2] - pb[0]
                geo[(src, NAMES[r[1]], "h_ratio")].append((r[2][3] - r[2][1]) / ph)
                geo[(src, NAMES[r[1]], "w_ratio")].append((r[2][2] - r[2][0]) / pw)
                geo[(src, NAMES[r[1]], "top_offset")].append((r[2][1] - pb[1]) / ph)
                geo[(src, NAMES[r[1]], "iou_with_person")].append(float(iou_matrix([r[2]], [pb])[0, 0]))
        for p in persons:
            torso = [r for r in rows if r[1] in (3, 4) and inter_over_first(r[2], p[2]) >= 0.5]
            head = [r for r in rows if r[1] in (1, 2) and inter_over_first(r[2], p[2]) >= 0.5]
            ks = {r[1] for r in torso}
            cover[(src, "torso", "vest" if ks == {3} else "no_vest" if ks == {4} else "both" if ks else "none")] += 1
            kh = {r[1] for r in head}
            cover[(src, "head", "hardhat" if kh == {1} else "no_hardhat" if kh == {2} else "both" if kh else "none")] += 1
    with open(a.output / "gt_geometry_by_source.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["source", "class", "stat", "n", "median", "p25", "p75"])
        for (src, cls, stat), v in sorted(geo.items()):
            if stat == "no_person_overlap":
                w.writerow([src, cls, stat, len(v), "", "", ""]); continue
            q = np.percentile(v, [25, 50, 75])
            w.writerow([src, cls, stat, len(v), round(q[1], 3), round(q[0], 3), round(q[2], 3)])
    with open(a.output / "gt_person_coverage_by_source.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["source", "region", "gt_state_on_person", "persons"])
        for k, v in sorted(cover.items()):
            w.writerow([*k, v])

    summary = {"scope": scope}
    for spec in a.run:
        name, path, disp = spec.split("=")
        disp = float(disp)
        meta, preds = load_run(Path(path))
        gt_rows, fp_rows = [], []
        for iid, img in images.items():
            src = img["source"]
            P = [p for p in preds.get(iid, []) if p[0] in EVAL]
            G = [g for g in gts.get(iid, []) if g[1] in EVAL]
            M = iou_matrix([g[2] for g in G], [p[2] for p in P])
            for gi, g in enumerate(G):
                same = [(M[gi, pj], P[pj][1]) for pj in range(len(P)) if P[pj][0] == g[1]]
                same_d = [x for x in same if x[1] >= disp]
                other_d = [(M[gi, pj], P[pj][0]) for pj in range(len(P)) if P[pj][0] != g[1] and P[pj][1] >= disp]
                best_same_d = max(same_d, default=(0, 0))
                best_same = max(same, default=(0, 0))
                best_other = max(other_d, default=(0, None))
                if best_same_d[0] >= .5: cat = "detected"
                elif best_same[0] >= .5: cat = "low_score"
                elif best_same_d[0] >= .1: cat = "mislocalized"
                elif best_other[0] >= .5: cat = "class_confusion"
                else: cat = "missed"
                gt_rows.append({"run": name, "image_id": iid, "record_id": img["record_id"], "source": src,
                                "gt_id": g[0], "class": NAMES[g[1]], "size": size_bucket(g[3]),
                                "rel_area": round(g[3] / (img["width"] * img["height"]), 5), "category": cat,
                                "best_same_iou_disp": round(float(best_same_d[0]), 3),
                                "best_same_iou_any": round(float(best_same[0]), 3),
                                "best_same_score_any": round(float(best_same[1]), 3),
                                "confused_with": NAMES.get(best_other[1], "") if best_other[0] >= .5 else "",
                                "gt_xyxy": [round(v, 1) for v in g[2]]})
            # displayed predictions that do not match a same-class GT
            for pj, p in enumerate(P):
                if p[1] < disp: continue
                ious_same = [M[gi, pj] for gi, g in enumerate(G) if g[1] == p[0]]
                if max(ious_same, default=0) >= .5: continue
                ious_other = [(M[gi, pj], g[1]) for gi, g in enumerate(G) if g[1] != p[0]]
                bo = max(ious_other, default=(0, None))
                if p[0] not in scope[src]: kind = "class_not_annotated_in_source"
                elif max(ious_same, default=0) >= .1: kind = "mislocalized"
                elif bo[0] >= .5: kind = "overlaps_other_class_gt"
                else: kind = "background_or_unlabelled"
                fp_rows.append({"run": name, "image_id": iid, "record_id": img["record_id"], "source": src,
                                "class": NAMES[p[0]], "score": round(p[1], 3), "kind": kind,
                                "other_class": NAMES.get(bo[1], "") if bo[0] >= .5 else "",
                                "pred_xyxy": [round(v, 1) for v in p[2]]})
        for fn, rows in (("gt_errors_%s.csv" % name, gt_rows), ("unmatched_predictions_%s.csv" % name, fp_rows)):
            with open(a.output / fn, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        t = collections.Counter((r["class"], r["category"]) for r in gt_rows)
        ts = collections.Counter((r["source"], r["class"], r["category"]) for r in gt_rows)
        tz = collections.Counter((r["size"], r["category"]) for r in gt_rows)
        fk = collections.Counter((r["class"], r["kind"]) for r in fp_rows)
        summary[name] = {"display_threshold": disp, "detector_config": meta.get("detector_config"),
                         "gt_by_class": {f"{c}|{k}": v for (c, k), v in sorted(t.items())},
                         "gt_by_source_class": {f"{s}|{c}|{k}": v for (s, c, k), v in sorted(ts.items())},
                         "gt_by_size": {f"{s}|{k}": v for (s, k), v in sorted(tz.items())},
                         "unmatched_by_class": {f"{c}|{k}": v for (c, k), v in sorted(fk.items())}}
    (a.output / "audit_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
