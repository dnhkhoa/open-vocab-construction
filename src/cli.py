"""Run the reconstructed pipeline and write auditable artifacts."""
import argparse
from dataclasses import asdict
from html import escape
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw

from .config import load_prompts
from .contracts import ImageSample, PromptSet
from .dataset import load_coco, load_manifest
from .models import GroundingDino, Sam2, YoloWorld
from .pipeline import MockDetector, run_sample


def save_preview(image, detections, masks, path):
    if masks:
        from pycocotools.mask import decode

        for mask in masks:
            rle = mask.segmentation
            bitmap = decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})
            stencil = Image.fromarray(bitmap * 105)
            image.paste((25, 180, 240), (0, 0, *image.size), stencil)
    draw = ImageDraw.Draw(image)
    for box in detections:
        color = "yellow" if box.label.startswith("no_") else "cyan"
        draw.rectangle(box.bbox_xyxy, outline=color, width=2)
        draw.text((box.bbox_xyxy[0], max(0, box.bbox_xyxy[1] - 12)),
                  f"{box.label} {box.confidence:.2f}", fill=color, stroke_width=1, stroke_fill="black")
    image.thumbnail((840, 840))
    image.save(path, quality=89)


def write_gallery(output, metadata, items):
    cards = []
    for item in items:
        if item["preview"]:
            cards.append(f'<article><img loading="lazy" src="{item["preview"]}" alt="">'
                         f'<p>{escape(item["record_id"])} · {item["boxes"]} boxes · {item["masks"]} masks</p>'
                         f'<a href="{item["json"]}">Detection and mask JSON</a></article>')
    title = f"{metadata['detector']} · {metadata['prompts']}"
    (output / "index.html").write_text(
        f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>{title}</title>'
        '<style>body{font:16px system-ui;margin:24px;background:#111827;color:white}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}'
        'article{background:#1f2937;padding:12px;border-radius:8px} img{width:100%}'
        'a{color:#7dd3fc}</style></head>'
        f'<body><h1>{title}</h1><p>Kết quả dự đoán trên {len(items)} ảnh. '
        'Khung vàng là nhãn trạng thái thiếu bảo hộ. '
        '<a href="summary.json">Thông số lần chạy</a></p><main>{"".join(cards)}</main></body></html>',
        encoding="utf-8"
    )


def write_json(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--coco", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--coco-manifest", type=Path)
    parser.add_argument("--record-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--partition", choices=["train", "val", "test", "unassigned"], default="unassigned")
    parser.add_argument("--detector", required=True, choices=["dino", "yolo", "mock"])
    parser.add_argument("--sam2", action="store_true")
    parser.add_argument("--confidence", type=float, help="Override the detector confidence on validation")
    parser.add_argument("--only-class", help="Restrict vocabulary for a validation diagnostic")
    parser.add_argument("--prompts", choices=["v2", "v3"], default="v3")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--previews", type=int, default=12)
    args = parser.parse_args()
    if args.image:
        with Image.open(args.image) as handle:
            width, height = handle.size
        record_id = args.image.stem
        samples = [ImageSample(record_id, record_id, args.image, width, height)]
    elif args.manifest:
        samples = load_manifest(args.manifest)
    else:
        if args.image_root is None:
            parser.error("--coco requires --image-root")
        samples = load_coco(args.coco, args.image_root, args.coco_manifest)
    if args.record_id:
        samples = [sample for sample in samples if sample.record_id == args.record_id]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        samples = samples[:args.limit]
    if not samples:
        parser.error("No samples matched")
    if args.sam2 and args.detector == "mock":
        parser.error("Use real detections when invoking SAM 2 from the CLI")
    if args.confidence is not None and (not 0 < args.confidence <= 1 or args.detector == "mock"):
        parser.error("--confidence requires a real detector and a threshold in (0, 1]")
    exploratory = args.confidence is not None or args.only_class is not None
    if exploratory and args.partition != "val":
        parser.error("Confidence and vocabulary diagnostics must be run on validation")
    prompts = load_prompts(args.prompts)
    if args.only_class:
        subset = tuple(entry for entry in prompts.entries if entry.label == args.only_class)
        if not subset:
            parser.error("--only-class must match an active prompt label")
        prompts = PromptSet(prompts.version, subset)
    args.output.mkdir(parents=True, exist_ok=False)
    constructors = {"dino": GroundingDino, "yolo": YoloWorld, "mock": lambda _: MockDetector()}
    overrides = {"confidence": args.confidence} if args.confidence is not None else {}
    detector = constructors[args.detector](args.device, **overrides)
    segmenter = Sam2(args.device) if args.sam2 else None
    metadata = {"schema_version": 1, "detector": detector.name, "prompts": prompts.version,
                "partition": args.partition, "device": args.device, "batch_size": 1,
                "is_mock": args.detector == "mock", "exploratory": exploratory, "detector_config": getattr(detector, "metadata", {}),
                "segmenter_config": segmenter.metadata if segmenter else None,
                "prompt_entries": [asdict(prompt) for prompt in prompts.entries]}
    if args.detector != "mock":
        import torch

        metadata.update(torch=str(torch.__version__), precision="fp32",
                        gpu=torch.cuda.get_device_name(0) if args.device == "cuda:0" else None)
    items = []
    for index, sample in enumerate(samples):
        start = perf_counter()
        image, result, masks = run_sample(sample, prompts, detector, segmenter)
        seconds = perf_counter() - start
        basename = f"{index + 1:05d}"
        filename = basename + ".json"
        write_json(args.output / filename, {**metadata, "record_id": sample.record_id,
                                            "latency_seconds": seconds, **asdict(result),
                                            "masks": [asdict(mask) for mask in masks]})
        preview = basename + ".jpg" if index < args.previews else None
        if preview:
            save_preview(image, result.detections, masks, args.output / preview)
        items.append({"record_id": sample.record_id, "image_id": sample.image_id, "json": filename,
                      "preview": preview, "boxes": len(result.detections), "masks": len(masks),
                      "latency_seconds": seconds})
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(samples):
            print(f"{detector.name} {index + 1}/{len(samples)} | {sample.record_id} | "
                  f"{len(result.detections)} boxes, {len(masks)} masks", flush=True)
    write_json(args.output / "summary.json", {**metadata, "items": items, "count": len(items),
                                             "boxes": sum(item["boxes"] for item in items),
                                             "masks": sum(item["masks"] for item in items)})
    write_gallery(args.output, metadata, items)


if __name__ == "__main__":
    main()
