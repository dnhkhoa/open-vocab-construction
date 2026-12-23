"""Side-by-side val images: baseline vs candidate at their display thresholds, GT in green.
Picks the images where the candidate gains / loses most matched PPE boxes (IoU>=0.5, same class),
plus person-state overlays for the candidate. Saved runs only."""
import json, sys, collections
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_errors import iou_matrix, load_run, NAMES

ds, out = Path(sys.argv[1]), Path(sys.argv[2])
base_name, base_path, base_cut = sys.argv[3].split("="); cand_name, cand_path, cand_cut = sys.argv[4].split("=")
states_dir = Path(sys.argv[5]) if len(sys.argv) > 5 else None
out.mkdir(parents=True, exist_ok=False)
val = json.loads((ds / "annotations/instances_val.json").read_text()); imgs = {i["id"]: i for i in val["images"]}
gts = collections.defaultdict(list)
for a in val["annotations"]:
    x, y, w, h = a["bbox"]; gts[a["image_id"]].append((a["category_id"], [x, y, x + w, y + h]))
PPE = (1, 3, 7, 9, 11)
_, B = load_run(Path(base_path)); _, C = load_run(Path(cand_path))
def matched(preds, iid, cut):
    n = 0
    for c in PPE:
        G = [b for k, b in gts[iid] if k == c]; P = [p[2] for p in preds.get(iid, []) if p[0] == c and p[1] >= cut]
        M = iou_matrix(G, P); used = set()
        for i in range(len(G)):
            j = max((j for j in range(len(P)) if j not in used), key=lambda j: M[i, j], default=None)
            if j is not None and M[i, j] >= .5: used.add(j); n += 1
    return n
diff = sorted(((matched(C, i, float(cand_cut)) - matched(B, i, float(base_cut)), i) for i in imgs))
pick = {"candidate_better": [i for d, i in diff[::-1][:4]], "candidate_worse": [i for d, i in diff[:4]]}
def draw(iid, preds, cut, title):
    im = Image.open(ds / imgs[iid]["file_name"]).convert("RGB"); d = ImageDraw.Draw(im)
    for c, b in gts[iid]:
        if c in PPE or c == 0: d.rectangle(b, outline=(0, 200, 0), width=2)
    for c, s, b in preds.get(iid, []):
        if s >= cut and c in PPE + (0, 2, 4):
            col = (255, 220, 0) if c in (2, 4) else (0, 180, 255) if c == 0 else (255, 40, 40)
            d.rectangle(b, outline=col, width=3); d.text((b[0] + 2, b[1] + 2), f"{NAMES[c]} {s:.2f}", fill=col)
    im.thumbnail((640, 640)); canvas = Image.new("RGB", (640, 660)); canvas.paste(im, (0, 20))
    ImageDraw.Draw(canvas).text((4, 4), title, fill=(255, 255, 255)); return canvas
index = {}
for kind, ids in pick.items():
    for k, iid in enumerate(ids):
        a = draw(iid, B, float(base_cut), f"{base_name} >= {base_cut} | {imgs[iid]['record_id']}")
        b = draw(iid, C, float(cand_cut), f"{cand_name} >= {cand_cut} | matched PPE delta {dict((i, d) for d, i in diff)[iid]:+d}")
        sheet = Image.new("RGB", (1280, 660)); sheet.paste(a, (0, 0)); sheet.paste(b, (640, 0))
        fn = f"{kind}_{k + 1}_{imgs[iid]['record_id']}.jpg"; sheet.save(out / fn, quality=85)
        index[fn] = {"image_id": iid, "record_id": imgs[iid]["record_id"], "source": imgs[iid]["source"],
                     "matched_ppe_base": matched(B, iid, float(base_cut)), "matched_ppe_candidate": matched(C, iid, float(cand_cut))}
(out / "index.json").write_text(json.dumps({"legend": "green=GT person/PPE, red=pred PPE, blue=pred person, yellow=pred no_*",
                                            "cases": index}, indent=1))
print(json.dumps(index, indent=1))
