"""Contact sheet of per-person state cases (pred person box drawn, GT boxes green)."""
import csv, json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw
root, rows_csv, out, gt_state, pred_state = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
ds = root / "data/processed/unified16_rebuild_candidate_v1"
val = json.loads((ds / "annotations/instances_val.json").read_text()); imgs = {i["id"]: i for i in val["images"]}
gts = {}
for a in val["annotations"]:
    x, y, w, h = a["bbox"]; gts.setdefault(a["image_id"], []).append((a["category_id"], [x, y, x + w, y + h]))
N = {1: "hardhat", 2: "no_hardhat", 3: "vest", 4: "no_vest"}
rows = [r for r in csv.DictReader(open(rows_csv)) if r["gt_state"] == gt_state and r["pred_state"] == pred_state]
pick = random.Random(7).sample(rows, min(12, len(rows))); tiles = []
for r in pick:
    iid = int(r["image_id"]); im = Image.open(ds / imgs[iid]["file_name"]).convert("RGB"); d = ImageDraw.Draw(im)
    pb = json.loads(r["person_xyxy"])
    for c, b in gts.get(iid, []):
        if c in N and b[0] >= pb[0] - 20 and b[2] <= pb[2] + 20 and b[1] >= pb[1] - 20 and b[3] <= pb[3] + 20:
            d.rectangle(b, outline=(0, 220, 0), width=2); d.text((b[0] + 2, b[1] + 2), N[c], fill=(0, 255, 0))
    d.rectangle(pb, outline=(255, 0, 0), width=3)
    s = max(pb[2] - pb[0], pb[3] - pb[1]) * 1.2; cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
    t = im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((300, 300))
    ImageDraw.Draw(t).text((3, 285), f"{r['record_id'][:24]} ev={r['evidence']}", fill=(255, 255, 0)); tiles.append(t)
sh = Image.new("RGB", (1200, 300 * ((len(tiles) + 3) // 4)))
for k, t in enumerate(tiles): sh.paste(t, ((k % 4) * 300, (k // 4) * 300))
out.parent.mkdir(parents=True, exist_ok=True); sh.save(out, quality=85)
print(len(rows), [r["record_id"] for r in pick])
