"""Contact sheets of audit cases (GT green, prediction red) for human review. Reads saved CSVs only."""
import csv, json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(sys.argv[1]); audit = Path(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=False)
ds = root / "data/processed/unified16_rebuild_candidate_v1"
val = json.loads((ds / "annotations/instances_val.json").read_text())
imgs = {i["id"]: i for i in val["images"]}
gts = {}
for a in val["annotations"]:
    x, y, w, h = a["bbox"]; gts.setdefault(a["image_id"], []).append((a["category_id"], [x, y, x + w, y + h]))
N = {0:"person",1:"hardhat",2:"no_hardhat",3:"vest",4:"no_vest",5:"mask",6:"no_mask",7:"gloves",9:"boots",11:"goggles",13:"cone",14:"machinery",15:"vehicle"}
gtrows = list(csv.DictReader(open(audit / "gt_errors_dino_tiny.csv")))
fprows = list(csv.DictReader(open(audit / "unmatched_predictions_dino_tiny.csv")))
rnd = random.Random(20261210)
sets = {
    "no_vest_detected": [r for r in gtrows if r["class"] == "no_vest" and r["category"] == "detected"],
    "no_vest_missed": [r for r in gtrows if r["class"] == "no_vest" and r["category"] == "missed"],
    "no_vest_pred_on_vest_gt": [r for r in fprows if r["class"] == "no_vest" and r["other_class"] == "vest"],
    "no_hardhat_pred_on_hardhat_gt": [r for r in fprows if r["class"] == "no_hardhat" and r["other_class"] == "hardhat"],
    "gloves_boots_pred_on_unlabelled_source": [r for r in fprows if r["class"] in ("gloves", "boots") and r["kind"] == "class_not_annotated_in_source"],
    "hardhat_missed_small": [r for r in gtrows if r["class"] == "hardhat" and r["category"] == "missed"],
    "vest_low_score": [r for r in gtrows if r["class"] == "vest" and r["category"] == "low_score"],
}
index = {}
for name, rows in sets.items():
    pick = rnd.sample(rows, min(8, len(rows)))
    tiles = []
    for r in pick:
        iid = int(r["image_id"]); im = Image.open(ds / imgs[iid]["file_name"]).convert("RGB")
        box = json.loads(r.get("gt_xyxy") or r.get("pred_xyxy"))
        d = ImageDraw.Draw(im)
        for c, b in gts.get(iid, []):
            if c in (0, 1, 2, 3, 4, 7, 9):
                d.rectangle(b, outline=(0, 200, 0), width=2); d.text((b[0] + 2, b[1] + 2), N.get(c, str(c)), fill=(0, 255, 0))
        d.rectangle(box, outline=(255, 0, 0), width=4)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        s = max(box[2] - box[0], box[3] - box[1]) * 2.5 + 80
        crop = im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((320, 320))
        ImageDraw.Draw(crop).text((4, 300), f"{r['record_id'][:26]} {r.get('score', r.get('best_same_score_any'))}", fill=(255, 255, 0))
        tiles.append(crop)
    sheet = Image.new("RGB", (320 * 4, 320 * ((len(tiles) + 3) // 4)))
    for k, t in enumerate(tiles): sheet.paste(t, ((k % 4) * 320, (k // 4) * 320))
    sheet.save(out / f"{name}.jpg", quality=85)
    index[name] = [{k: r[k] for k in r if k in ("image_id", "record_id", "source", "class", "category", "kind", "score", "other_class", "gt_xyxy", "pred_xyxy", "best_same_score_any")} for r in pick]
(out / "cases.json").write_text(json.dumps(index, indent=1))
