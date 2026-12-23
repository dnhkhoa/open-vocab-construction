"""Parity of the app path with the offline evaluation, on VAL.

1. Detector: the app's HFGroundedDetector (fine-tuned checkpoint, loaded and hash-checked from config)
   is run on N val images and compared with the saved evaluation run (same boxes and scores?).
2. Person states: the app's person_ppe_states + VestCropCheck (rule V3) on the SAVED run's detections
   are compared person by person with scripts/vest_crop.py states_V3.json (vest) and
   person_state_v2 states_hardhat.json (hardhat).
"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
ROOT = R.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(R / "app"))
from PIL import Image  # noqa: E402
from src.config import load_prompts  # noqa: E402
from src.contracts import DetectionRecord, ImageSample  # noqa: E402
from src.dataset import safe_path  # noqa: E402
import ovd_upgrade as up  # noqa: E402

D = ROOT / "data/processed/unified16_rebuild_candidate_v1"
RUN = R / "runs/F1_e6"
val = json.loads((D / "annotations/instances_val.json").read_text())
images = {i["id"]: i for i in val["images"]}
summary = json.loads((RUN / "summary.json").read_text())
saved = {}
for it in summary["items"]:
    f = json.loads((RUN / it["json"]).read_text())
    saved[it["image_id"]] = [DetectionRecord(d["detection_id"], d["class_id"], d["label"], d["confidence"],
                                             tuple(d["bbox_xyxy"])) for d in f["detections"]]
report = {}

# 1. detector parity on the first 30 val images
det = up.HFGroundedDetector("cuda:0", "llmdet_base_ft")
prompts = load_prompts("v3")
diffs = []
for iid in list(saved)[:30]:
    im = images[iid]
    img = Image.open(safe_path(D, im["file_name"])).convert("RGB")
    res = det.predict(ImageSample(iid, im["record_id"], Path("x"), im["width"], im["height"]), img, prompts)
    a = sorted((d.class_id, round(d.confidence, 3)) for d in res.detections)
    b = sorted((d.class_id, round(d.confidence, 3)) for d in saved[iid])
    maxdiff = max([abs(x[1] - y[1]) for x, y in zip(a, b)] + [0])
    diffs.append({"image_id": iid, "app_boxes": len(a), "saved_boxes": len(b),
                  "same_classes": [x[0] for x in a] == [y[0] for y in b], "max_score_diff": maxdiff})
report["detector"] = {"images": len(diffs), "count_equal": sum(d["app_boxes"] == d["saved_boxes"] for d in diffs),
                      "max_abs_score_diff": max(d["max_score_diff"] for d in diffs),
                      "metadata": det.metadata, "per_image": diffs}
del det

# 2. state parity on all val images from the saved detections
vc = up.VestCropCheck("cuda:0")
ref_vest = json.loads((R / "vest_crop/apply_F1_e6/states_V3.json").read_text())
ref_hat = json.loads((R / "person_state_v2/F1_e6/states_hardhat.json").read_text())
cnt = {"vest": [0, 0], "hardhat": [0, 0]}; mism = []; pdiff = 0.0
for iid in images:
    im = images[iid]
    st = up.person_ppe_states(saved.get(iid, []))
    if st:
        img = Image.open(safe_path(D, im["file_name"])).convert("RGB")
        vc.apply(img, st); up.set_priority(st)
    for name, ref in (("vest", ref_vest), ("hardhat", ref_hat)):
        R_ = {tuple(round(v, 2) for v in d["person_xyxy"]): d for d in ref.get(str(iid), [])}
        for p in st:
            k = tuple(round(v, 2) for v in p["bbox_xyxy"])
            r = R_.get(k)
            want = None if r is None else r["state"].replace("missing", "missing_candidate")
            cnt[name][1] += 1
            want_pr = None if r is None or want != "missing_candidate" else ("high" if r["neg_prompt_score"] >= .35 else "normal")
            if want == p[name]["state"] and want_pr == p[name]["priority"]:
                cnt[name][0] += 1
            else:
                mism.append({"image_id": iid, "ppe": name, "app": p[name]["state"], "script": want,
                             "app_priority": p[name]["priority"], "script_priority": want_pr,
                             "app_reason": p[name]["reason"]})
            if name == "vest" and r is not None and r.get("p_vest_crop") is not None and p["vest"].get("crop_p_vest") is not None:
                pdiff = max(pdiff, abs(r["p_vest_crop"] - p["vest"]["crop_p_vest"]))
report["states"] = {k: {"equal": v[0], "persons": v[1]} for k, v in cnt.items()}
report["states"]["max_abs_crop_prob_diff_cpu_vs_gpu"] = pdiff
report["states"]["mismatches"] = mism[:50]
report["states"]["mismatch_count"] = len(mism)
out = R / "verification/parity_ft_app_v2_priority.json"
out.write_text(json.dumps(report, indent=1))
print(json.dumps({k: (v if k != "detector" else {kk: vv for kk, vv in v.items() if kk != "per_image"})
                  for k, v in report.items()}, indent=1)[:4000])
