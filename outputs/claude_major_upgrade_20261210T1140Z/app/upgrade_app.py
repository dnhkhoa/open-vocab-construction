"""Image app with the optional upgrade profile. Serves on its own port; src/image_app.py is unchanged.

Run from the project root:
  .venv-runtime/bin/python outputs/claude_major_upgrade_20261210T1140Z/app/upgrade_app.py --port 17071
"""
import argparse
import base64
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))

import src.image_app as base  # noqa: E402
from src.contracts import ImageSample  # noqa: E402
from src.image_app_render import render_preview  # noqa: E402
from src.pipeline import run_decoded_sample  # noqa: E402
from src.ppe_roi_run import metadata  # noqa: E402
from ovd_upgrade import CONFIG, HFGroundedDetector, VestCropCheck, person_ppe_states, set_priority  # noqa: E402

UPGRADE = CONFIG["app_profiles"]          # profile -> {"detector": key, "display": thr}
base.PROFILES = tuple(base.PROFILES) + tuple(UPGRADE)
base.ASSETS = HERE / "assets"


class Floor:
    """Keep every box >= floor for person-state evidence; remember them, return display boxes."""
    def __init__(self, detector, display):
        self.detector, self.display, self.name, self.metadata = detector, display, detector.name, detector.metadata
        self.all = ()

    def predict(self, sample, image, prompts):
        result = self.detector.predict(sample, image, prompts)
        self.all = result.detections
        return replace(result, detections=tuple(d for d in result.detections if d.confidence >= self.display))


def mark_states(jpeg, native_size, states):
    """Draw per-person state tags on the rendered preview (red = missing, grey = insufficient)."""
    from io import BytesIO
    from PIL import Image, ImageDraw
    frame = Image.open(BytesIO(jpeg)).convert("RGB")
    sx, sy = frame.width / native_size[0], frame.height / native_size[1]
    draw = ImageDraw.Draw(frame)
    short = {"hardhat": "mu", "vest": "ao"}
    for p in states:
        x1, y1, x2, y2 = p["bbox_xyxy"]
        miss = [short[k] + ("!" if p[k].get("priority") == "high" else "") for k in short
                if p[k]["state"] == "missing_candidate"]
        unk = [short[k] for k in short if p[k]["state"] == "insufficient_evidence"]
        if not miss and not unk:
            continue
        color = "#ff4d4d" if miss else "#bdbdbd"
        draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=color, width=3 if miss else 1)
        text = ("can xem: thieu " + "+".join(miss) if miss else "") + (" ?" + "+".join(unk) if unk else "")
        top = min(frame.height - 15, y2 * sy + 1)
        w = draw.textlength(text.strip())
        draw.rectangle((x1 * sx, top, x1 * sx + w + 5, top + 14), fill="#2a0f0f" if miss else "#222222")
        draw.text((x1 * sx + 2, top), text.strip(), fill=color)
    out = BytesIO(); frame.save(out, format="JPEG", quality=89)
    return out.getvalue()


class UpgradeAnalyzer(base.ImageAnalyzer):
    vest_check = None

    def real_detector(self, device, profile):
        if profile in UPGRADE:
            return HFGroundedDetector(device, UPGRADE[profile]["detector"])
        return super().real_detector(device, profile)

    def process(self, body, profile, use_masks):
        if profile not in UPGRADE:
            return super().process(body, profile, use_masks)
        start = perf_counter()
        image = base.decode_photo(body)
        decoded = perf_counter()
        cold_detector = profile not in self.detectors
        if cold_detector:
            self.detectors[profile] = self.make_detector(self.device, profile)
        detector = self.detectors[profile]
        cold_segmenter = use_masks and self.segmenter is None
        if cold_segmenter:
            self.segmenter = self.make_segmenter(self.device)
        segmenter = self.segmenter if use_masks else None
        context = metadata(detector, self.prompts, self.device, profile, "unassigned", segmenter)
        context["precision"] = detector.metadata["precision"]
        setup = perf_counter()
        image_id = uuid4().hex
        sample = ImageSample(image_id, image_id, Path("uploaded-image"), *image.size)
        cap = UPGRADE[profile]["display"]
        floor = Floor(detector, cap)
        timed_detector = base.TimedPredictor(floor, self.synchronize)
        timed_segmenter = base.TimedPredictor(segmenter, self.synchronize) if segmenter else None
        _, result, masks = run_decoded_sample(sample, image, self.prompts, timed_detector, timed_segmenter,
                                              max_masks=base.MAX_MASKS if segmenter else None)
        inferred = perf_counter()
        states = person_ppe_states(floor.all)
        vest_meta = None
        if UPGRADE[profile].get("vest_crop") and states:
            if self.vest_check is None:
                self.vest_check = VestCropCheck(self.device)
            self.vest_check.apply(image, states)
            set_priority(states)    # the crop check can change a vest state
        if UPGRADE[profile].get("vest_crop"):
            vest_meta = self.vest_check.metadata if self.vest_check else {"loaded": False, "reason": "no person"}
        state_ms = (perf_counter() - inferred) * 1000
        shown = result.detections   # no_* boxes stay visible and are listed for review, as in the other profiles
        preview = base64.b64encode(mark_states(render_preview(image, shown, masks), image.size, states)).decode("ascii")
        flagged = [d.detection_id for d in shown if d.label.startswith("no_")] + [
            p["person_id"] for p in states if any(p[k]["state"] == "missing_candidate" for k in ("hardhat", "vest"))]
        eligible = {e.class_id for e in self.prompts.entries if e.segmentation_eligible}
        return {
            "prediction": {**context, **asdict(replace(result, detections=shown)), "display_cutoff": cap,
                           "record_id": image_id, "is_mock": False,
                           "masks": [asdict(m) for m in masks],
                           "review_candidate_ids": flagged,
                           "person_ppe_states": states,
                           "person_state_config": CONFIG["person_state"],
                           "vest_crop_check": vest_meta,
                           "person_state_note": ("missing_candidate = no PPE box on an assessable body region (a detector miss is possible); "
                                                 "insufficient_evidence = weak score, small or occluded person, shared box, or a detector/crop conflict. "
                                                 "Both need human confirmation. priority=high: a no_* box also lies on the region (reviewer ranking only)."),
                           "mask_eligible_count": sum(d.class_id in eligible for d in shown),
                           "mask_limit": base.MAX_MASKS if use_masks else None, "crop_trace": None},
            "preview_jpeg_base64": preview,
            "timing": {"decode_ms": (decoded - start) * 1000, "setup_ms": (setup - decoded) * 1000,
                       "detector_ms": timed_detector.ms, "segmenter_ms": timed_segmenter.ms if timed_segmenter else 0.,
                       "person_state_ms": state_ms, "render_ms": (perf_counter() - inferred) * 1000 - state_ms,
                       "server_work_ms": (perf_counter() - start) * 1000,
                       "cold_detector": cold_detector, "cold_segmenter": cold_segmenter},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17071)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    with base.open_server(args.port, UpgradeAnalyzer(args.device)) as server:
        print(f"Upgrade image analysis ready at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
