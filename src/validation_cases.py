"""Select review examples from source labels and predictions on a validation split."""
import argparse
from collections import defaultdict
import csv
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .compare_prompts import iou
from .dataset import safe_path
from .validation_report import read_json


def load_predictions(run):
    summary = read_json(run / "summary.json")
    if summary.get("is_mock") or summary.get("partition") != "val":
        raise ValueError("Review requires a real validation run")
    images = {}
    for item in summary["items"]:
        document = read_json(safe_path(run, item["json"]))
        key = document["image_id"]
        if key != item["image_id"] or key in images:
            raise ValueError(f"Invalid run image identity: {key}")
        images[key] = document
    return images


def strongest_overlap(box, entries):
    return max((iou(box, row["bbox_xyxy"]) for row in entries), default=0.0)


def candidate_cases(images, gt_by_image, dino, yolo):
    hypotheses = defaultdict(list)
    for key, meta in images.items():
        gt = gt_by_image[key]
        d = dino[key]["detections"]
        y = yolo[key]["detections"]
        gt_vest = [r for r in gt if r["label"] == "vest"]
        gt_no_vest = [r for r in gt if r["label"] == "no_vest"]
        predicted_person = [r for r in d if r["label"] == "person"]
        yolo_no_vest = [r for r in y if r["label"] == "no_vest"]
        for r in d:
            if r["label"] != "no_vest":
                continue
            box = r["bbox_xyxy"]
            overlap_vest = strongest_overlap(box, gt_vest)
            overlap_no_vest = strongest_overlap(box, gt_no_vest)
            overlap_person = strongest_overlap(box, predicted_person)
            if overlap_vest >= .60:
                hypotheses["vest_conflict"].append((overlap_vest, key, r, "DINO no_vest vs source vest"))
            if gt_no_vest and overlap_person >= .80 and overlap_no_vest < .50:
                hypotheses["torso_geometry"].append((overlap_person, key, r, "DINO no_vest near predicted person extent"))
        for r in yolo_no_vest:
            overlap = strongest_overlap(r["bbox_xyxy"], gt_no_vest)
            if meta["source"] in {"css", "construction_ppe"} and overlap < .50:
                hypotheses["yolo_no_vest_unmatched"].append(
                    (r["confidence"], key, r, "YOLO no_vest without matching source annotation at IoU 0.50"))
        for r in gt_no_vest:
            box = r["bbox_xyxy"]
            overlap = strongest_overlap(box, yolo_no_vest)
            if overlap < .50:
                width = box[2] - box[0]
                height = box[3] - box[1]
                priority = width * height / (meta["width"] * meta["height"])
                hypotheses["missing_no_vest"].append((priority, key, r, "Source no_vest without YOLO match at IoU 0.50"))
        for r in gt:
            if r["label"] == "hardhat":
                box = r["bbox_xyxy"]
                left = strongest_overlap(box, (p for p in d if p["label"] == "hardhat"))
                right = strongest_overlap(box, (p for p in y if p["label"] == "hardhat"))
                if min(left, right) >= .70:
                    hypotheses["matching_hardhat"].append((min(left, right), key, r, "Both detectors overlap source hardhat"))
    return hypotheses


def choose_cases(hypotheses, images):
    selected = []
    used = set()
    for category in ("yolo_no_vest_unmatched", "vest_conflict", "torso_geometry",
                     "missing_no_vest", "matching_hardhat"):
        per_source = defaultdict(int)
        count = 0
        for priority, key, focus, note in sorted(hypotheses[category], key=lambda v: (-v[0], v[1])):
            source = images[key]["source"]
            if key in used or per_source[source] == 3:
                continue
            used.add(key)
            per_source[source] += 1
            selected.append((category, priority, key, focus, note))
            count += 1
            if count == 6:
                break
    return selected


def focus_region(size, box):
    width, height = size
    x1, y1, x2, y2 = box
    margin_x = max(40, (x2 - x1) * 0.6, width * 0.04)
    margin_y = max(40, (y2 - y1) * 0.6, height * 0.04)
    return (max(0, int(x1 - margin_x)), max(0, int(y1 - margin_y)),
            min(width, int(x2 + margin_x + 1)), min(height, int(y2 + margin_y + 1)))


def panel(image, annotations, focus, title, hue, region):
    x1, y1, x2, y2 = region
    thumb = ImageOps.contain(image.crop(region), (350, 258))
    scale_x, scale_y = thumb.width / (x2 - x1), thumb.height / (y2 - y1)
    left = (360 - thumb.width) // 2
    top = 24 + (258 - thumb.height) // 2
    tile = Image.new("RGB", (360, 284), "#172132")
    tile.paste(thumb, (left, top))
    draw = ImageDraw.Draw(tile)

    def project(box):
        a, b, c, d = box
        return (left + (max(x1, a) - x1) * scale_x, top + (max(y1, b) - y1) * scale_y,
                left + (min(x2, c) - x1) * scale_x, top + (min(y2, d) - y1) * scale_y)

    for row in annotations:
        box = row["bbox_xyxy"]
        if row["label"] != focus["label"] and row["label"] not in {"vest", "person", "no_vest"}:
            continue
        if iou(box, focus["bbox_xyxy"]) <= .01:
            continue
        mapped = project(box)
        draw.rectangle(mapped, outline=hue, width=2)
        if region != (0, 0, *image.size):
            score = f' {row["confidence"]:.2f}' if "confidence" in row else ""
            draw.text((mapped[0] + 1, max(top, mapped[1] - 13)), row["label"] + score,
                      fill=hue, stroke_width=2, stroke_fill="black")
    draw.rectangle(project(focus["bbox_xyxy"]), outline="#f9da45", width=1)
    draw.text((6, 5), title, fill="white")
    return tile


def prepare(coco, dataset, dino_run, yolo_run, out):
    doc = read_json(coco)
    images = {row["id"]: row for row in doc["images"]}
    categories = {row["id"]: row["name"] for row in doc["categories"]}
    gt = defaultdict(list)
    for row in doc["annotations"]:
        if row.get("iscrowd", 0):
            continue
        x, y, w, h = row["bbox"]
        gt[row["image_id"]].append({"bbox_xyxy": [x, y, x + w, y + h],
                                    "label": categories[row["category_id"]]})
    dino, yolo = load_predictions(dino_run), load_predictions(yolo_run)
    if set(images) != set(dino) or set(images) != set(yolo):
        raise ValueError("Both prediction views must cover the same supplied split")
    selected = choose_cases(candidate_cases(images, gt, dino, yolo), images)
    out.mkdir(parents=True, exist_ok=False)
    rows, cards = [], []
    for index, (category, priority, key, focus, note) in enumerate(selected, 1):
        item = images[key]
        source_path = safe_path(dataset, item["file_name"])
        with Image.open(source_path) as handle:
            base = handle.convert("RGB")
        strip = Image.new("RGB", (1080, 568))
        region = focus_region(base.size, focus["bbox_xyxy"])
        for number, (annotations, label, color) in enumerate(((gt[key], "Source annotations", "#7ee787"),
                (dino[key]["detections"], "Grounding DINO v3", "#ffae48"),
                (yolo[key]["detections"], "YOLO-World v3", "#63b6ff"))):
            strip.paste(panel(base, annotations, focus, label, color, (0, 0, *base.size)), (number * 360, 0))
            strip.paste(panel(base, annotations, focus, label + " / crop", color, region), (number * 360, 284))
        name = f"case_{index:02d}.jpg"
        strip.save(out / name, quality=83, optimize=True)
        rows.append({"category": category, "image_id": key, "record_id": item["record_id"],
                     "source": item["source"], "priority": round(priority, 5), "note": note,
                     "focus_box_xyxy": str(focus["bbox_xyxy"]), "source_photo": str(source_path),
                     "panel": name, "human_decision": "", "reviewer": ""})
        cards.append(f'<article><h2>{index}. {escape(category)} | image {key}</h2>'
                     f'<p>{escape(note)}. Unreviewed selection.</p>'
                     f'<img src="{name}" loading="lazy" alt="Comparison for image {key}"></article>')
    with (out / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fieldnames = ("category", "image_id", "record_id", "source", "priority", "note", "focus_box_xyxy",
                      "source_photo", "panel", "human_decision", "reviewer")
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (out / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Validation review</title>'
        '<style>body{background:#111827;color:#f8fafc;font:16px system-ui;max-width:1080px;margin:24px auto}'
        'img{width:100%}article{margin-block:26px}</style><main><h1>Validation review</h1>'
        '<p>Yellow traces the selected box. Selected cases need a human decision.</p>'
        + "".join(cards) + "</main></html>", encoding="utf-8")
    return len(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("coco", "dataset", "dino", "yolo", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    print(f"Prepared {prepare(args.coco, args.dataset, args.dino, args.yolo, args.output)} review cases")


if __name__ == "__main__":
    main()
