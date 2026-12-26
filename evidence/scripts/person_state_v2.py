"""Track B: per-person PPE state from POSITIVE PPE evidence on saved detector runs (no new inference).

Region geometry (head / torso bands relative to a person box) is estimated on TRAIN GT only.
At inference only predicted boxes are used. GT is used only for scoring.
States: has_ppe / missing / insufficient_evidence.
"""
import argparse, json, csv, collections, itertools
from pathlib import Path
import numpy as np

PPE = {"vest": {"pos": 3, "neg": 4, "region": "torso"}, "hardhat": {"pos": 1, "neg": 2, "region": "head"}}


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def iou(a, b):
    i = inter(a, b); return i / (area(a) + area(b) - i + 1e-9)


def gt_boxes(doc):
    out = collections.defaultdict(list)
    for an in doc["annotations"]:
        x, y, w, h = an["bbox"]; out[an["image_id"]].append((an["category_id"], [x, y, x + w, y + h]))
    return out


def owner(box, persons):
    best = max(persons, key=lambda p: inter(box, p) / max(area(box), 1e-9), default=None)
    if best is None or inter(box, best) / max(area(box), 1e-9) < .5:
        return None
    return best


def learn_geometry(train_doc):
    """Median relative band of PPE GT (pos or neg) inside the owning GT person, train split only."""
    gts = gt_boxes(train_doc); rel = collections.defaultdict(list)
    for iid, rows in gts.items():
        persons = [b for c, b in rows if c == 0]
        for c, b in rows:
            for name, spec in PPE.items():
                if c in (spec["pos"], spec["neg"]):
                    p = owner(b, persons)
                    if p is None: continue
                    pw, ph = p[2] - p[0], p[3] - p[1]
                    rel[spec["region"]].append(((b[0] - p[0]) / pw, (b[1] - p[1]) / ph, (b[2] - p[0]) / pw, (b[3] - p[1]) / ph))
    geo = {}
    for k, v in rel.items():
        v = np.clip(np.array(v), 0, 1)
        geo[k] = {"rel_xyxy": [float(x) for x in np.median(v, axis=0)], "n_train": len(v)}
    return geo


def region(person, rel):
    pw, ph = person[2] - person[0], person[3] - person[1]
    return [person[0] + rel[0] * pw, person[1] + rel[1] * ph, person[0] + rel[2] * pw, person[1] + rel[3] * ph]


def nms(boxes, thr):
    keep = []
    for b in sorted(boxes, key=lambda x: -x[1]):
        if all(iou(b[2], k[2]) < thr for k in keep): keep.append(b)
    return keep


def infer_states(preds, geo, cfg, name):
    """preds: list of (class_id, score, xyxy). Returns list of person dicts."""
    spec = PPE[name]; rel = geo[spec["region"]]["rel_xyxy"]
    persons = nms([p for p in preds if p[0] == 0 and p[1] >= cfg["s_person"]], .6)
    regs = [region(p[2], rel) for p in persons]
    ev = [0.0] * len(persons); neg = [0.0] * len(persons); shared = [0.0] * len(persons)
    for c, s, b in preds:
        if c not in (spec["pos"], spec["neg"]) or s < cfg["floor"]: continue
        # a PPE box counts for a person only if it lies mostly in that person's region and in no
        # other person's region; a box in two regions is "shared" and sends both persons to review
        fr = [inter(b, r) / max(area(b), 1e-9) for r in regs]
        hits = [j for j, f in enumerate(fr) if f >= cfg["min_overlap"]]
        if not hits: continue
        if len(hits) > 1 and c == spec["pos"]:
            for j in hits: shared[j] = max(shared[j], s)
            continue
        j = max(hits, key=lambda k: fr[k])
        if c == spec["pos"]: ev[j] = max(ev[j], s)
        else: neg[j] = max(neg[j], s)
    out = []
    for j, (p, r) in enumerate(zip(persons, regs)):
        h = p[2][3] - p[2][1]
        # occlusion: share of the region covered by other person boxes whose bottom edge is lower (closer)
        cover = max([inter(r, q[2]) / max(area(r), 1e-9) for k, q in enumerate(persons)
                     if k != j and q[2][3] > p[2][3]], default=0.0)
        assessable = h >= cfg["h_min"] and cover < cfg["max_cover"]
        e = ev[j]
        if cfg.get("mode") == "direct_negation":
            # baseline: what the current app shows. A person is flagged only when a no_* prompt box
            # >= display threshold falls on its region; otherwise has_ppe if a positive box, else unflagged.
            st = "missing" if neg[j] >= cfg["t_pos"] else ("has_ppe" if e >= cfg["t_pos"] else "insufficient_evidence")
        elif e >= cfg["t_pos"]: st = "has_ppe"
        elif shared[j] >= cfg["t_neg"]: st = "insufficient_evidence"
        elif e < cfg["t_neg"] and assessable: st = "missing"
        else: st = "insufficient_evidence"
        overlap = max([iou(p[2], q[2]) for k, q in enumerate(persons) if k != j], default=0.0)
        case = ("shared_ppe_box" if shared[j] >= cfg["t_neg"] else "small" if h < cfg["h_min"]
                else "occluded" if cover >= cfg["max_cover"] else "overlapping_persons" if overlap >= .3 else "clear")
        out.append({"person_xyxy": p[2], "person_score": p[1], "region_xyxy": r, "evidence": ev[j],
                    "neg_prompt_score": neg[j], "shared_box_score": shared[j], "height_px": h, "occlusion": cover,
                    "person_overlap_iou": overlap, "case": case, "assessable": assessable, "state": st})
    return out


def score_states(states_by_img, gts, images, name, sources):
    spec = PPE[name]
    tally = collections.Counter(); rows = []; cases = collections.Counter()
    for iid, img in images.items():
        if img["source"] not in sources: continue
        G = gts.get(iid, []); gp = [b for c, b in G if c == 0]
        gstate = []
        # a GT PPE box inside two GT persons defines neither person's state (counted as "ambiguous")
        owners = {}
        for k, (c, x) in enumerate(G):
            if c in (spec["pos"], spec["neg"]):
                owners[k] = [gi for gi, b in enumerate(gp) if inter(x, b) / max(area(x), 1e-9) >= .5]
        for gi, b in enumerate(gp):
            mine = [k for k, o in owners.items() if gi in o]
            if any(len(owners[k]) > 1 for k in mine):
                gstate.append("ambiguous"); continue
            ks = {G[k][0] for k in mine}
            gstate.append("has_ppe" if ks == {spec["pos"]} else "missing" if ks == {spec["neg"]} else "unknown")
        P = sorted(states_by_img.get(iid, []), key=lambda d: -d["person_score"])
        used = set()
        for d in P:
            best, bi = 0, None
            for gi, b in enumerate(gp):
                if gi in used: continue
                v = iou(d["person_xyxy"], b)
                if v > best: best, bi = v, gi
            if bi is not None and best >= .5:
                used.add(bi); g = gstate[bi]
                tally[(g, d["state"])] += 1
                cases[(d["case"], g, d["state"])] += 1
                rows.append({"case": d["case"], "image_id": iid, "record_id": img["record_id"], "source": img["source"], "gt_state": g,
                             "pred_state": d["state"], "evidence": round(d["evidence"], 3),
                             "height_px": round(d["height_px"]), "person_xyxy": [round(v) for v in d["person_xyxy"]]})
            else:
                tally[("no_gt_person", d["state"])] += 1
        for gi, g in enumerate(gstate):
            if gi not in used: tally[(g, "person_not_detected")] += 1
    tp = tally[("missing", "missing")]; fp = tally[("has_ppe", "missing")]
    gt_missing = sum(v for (g, s), v in tally.items() if g == "missing")
    pred_missing_known = tp + fp
    matched_known = sum(v for (g, s), v in tally.items() if g in ("missing", "has_ppe") and s != "person_not_detected")
    insuff = sum(v for (g, s), v in tally.items() if g in ("missing", "has_ppe") and s == "insufficient_evidence")
    m = {"tp_missing": tp, "false_alarm_missing_on_has_ppe": fp,
         "precision_missing": tp / pred_missing_known if pred_missing_known else None,
         "recall_missing_all_gt": tp / gt_missing if gt_missing else None, "gt_missing_persons": gt_missing,
         "has_ppe_called_missing_rate": fp / max(1, sum(v for (g, s), v in tally.items() if g == "has_ppe")),
         "insufficient_rate_on_matched_known": insuff / matched_known if matched_known else None,
         "denominator_precision": pred_missing_known, "denominator_recall": gt_missing,
         "matched_known_persons": matched_known,
         "missing_on_unknown_gt": tally[("unknown", "missing")], "missing_on_ambiguous_gt": tally[("ambiguous", "missing")],
         "missing_on_unmatched_pred_person": tally[("no_gt_person", "missing")],
         "all_missing_candidates": sum(v for (g, s), v in tally.items() if s == "missing"),
         "by_case": {f"{c}|{g}->{s}": v for (c, g, s), v in sorted(cases.items())},
         "confusion": {f"{g}->{s}": v for (g, s), v in sorted(tally.items())}}
    return m, rows


def derived_boxes(states, name):
    spec = PPE[name]; out = []
    for d in states:
        if d["state"] != "missing": continue  # only missing candidates; insufficient cases are not alerts
        out.append((spec["neg"], d["person_score"] * (1 - d["evidence"]), d["region_xyxy"]))
    return out


def coco_ap(gt_doc, images, preds_by_img, cat, img_filter=None):
    from contextlib import redirect_stdout
    from io import StringIO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    imgs = [i for i in images if img_filter is None or img_filter(images[i])]
    rows = [{"image_id": i, "category_id": c, "score": float(s), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            for i in imgs for c, s, b in preds_by_img.get(i, []) if c == cat]
    with redirect_stdout(StringIO()):
        gt = COCO(); gt.dataset = gt_doc; gt.createIndex()
        if not rows: return 0.0, 0.0
        dt = gt.loadRes(rows); ev = COCOeval(gt, dt, "bbox"); ev.params.catIds = [cat]; ev.params.imgIds = imgs
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])


def load_run(run):
    s = json.loads((run / "summary.json").read_text()); out = {}
    for it in s["items"]:
        f = json.loads((run / it["json"]).read_text())
        out[it["image_id"]] = [(d["class_id"], d["confidence"], d["bbox_xyxy"]) for d in f["detections"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--s-person", type=float, default=.35)
    ap.add_argument("--floor", type=float, default=.20)
    ap.add_argument("--t-pos", type=float, default=.35)
    ap.add_argument("--t-neg", type=float, default=.20)
    ap.add_argument("--h-min", type=float, default=48)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    train = json.loads((a.dataset / "annotations/instances_train.json").read_text())
    val = json.loads((a.dataset / ("annotations/instances_" + __import__("os").environ["EVAL_SPLIT"] + ".json")).read_text())
    geo = learn_geometry(train)
    images = {i["id"]: i for i in val["images"]}; gts = gt_boxes(val); preds = load_run(a.run)
    base = {"s_person": a.s_person, "floor": a.floor, "t_pos": a.t_pos, "t_neg": a.t_neg, "h_min": a.h_min,
            "max_cover": .5, "min_overlap": .3}
    report = {"run": str(a.run), "geometry_from_train": geo, "predeclared_config": base, "results": {}}
    labelled = {"css", "construction_ppe"}
    configs = [("predeclared", base), ("baseline_direct_negation", {**base, "mode": "direct_negation"})]
    if a.grid:
        for tp_, tn_, hm in itertools.product([.25, .30, .35, .40, .50], [.10, .15, .20, .25, .30], [0, 32, 48, 80]):
            if tn_ <= tp_: configs.append((f"tpos{tp_}_tneg{tn_}_h{hm}", {**base, "t_pos": tp_, "t_neg": tn_, "h_min": hm}))
    for cname, cfg in configs:
        res = {}
        for name in PPE:
            S = {i: infer_states(preds.get(i, []), geo, cfg, name) for i in images}
            m, rows = score_states(S, gts, images, name, labelled)
            D = {i: derived_boxes(S[i], name) for i in images}
            std = coco_ap(val, images, D, PPE[name]["neg"])
            sa = coco_ap(val, images, D, PPE[name]["neg"], lambda im: im["source"] in labelled)
            direct = coco_ap(val, images, {i: [p for p in preds.get(i, []) if p[1] >= a.floor] for i in images}, PPE[name]["neg"])
            direct_sa = coco_ap(val, images, {i: [p for p in preds.get(i, []) if p[1] >= a.floor] for i in images},
                                PPE[name]["neg"], lambda im: im["source"] in labelled)
            m.update({"derived_box_AP50_standard": std[0], "derived_box_AP50_95_standard": std[1],
                      "derived_box_AP50_source_aware": sa[0], "direct_prompt_AP50_standard": direct[0],
                      "direct_prompt_AP50_95_standard": direct[1], "direct_prompt_AP50_source_aware": direct_sa[0]})
            res[name] = m
            if cname == "predeclared":
                with open(a.output / f"person_rows_{name}.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
                (a.output / f"states_{name}.json").write_text(json.dumps({str(k): v for k, v in S.items()}))
        report["results"][cname] = res
    (a.output / "person_state_report.json").write_text(json.dumps(report, indent=1))
    p = report["results"]["predeclared"]
    print(json.dumps({"geometry": geo, **{k: {kk: vv for kk, vv in v.items() if kk != "confusion"} for k, v in p.items()}}, indent=1))
    for k, v in p.items(): print(k, v["confusion"])


if __name__ == "__main__":
    main()
