"""Private image analysis demo for localhost over an SSH forward."""
import argparse
import base64
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from PIL import Image, ImageOps

from .config import load_prompts
from .contracts import ImageSample
from .image_app_render import render_preview
from .models import GroundingDino, Sam2
from .pipeline import run_decoded_sample
from .ppe_roi_run import DISPLAY_CUTOFF, DisplayFilter, candidate_model, metadata, serializable_trace


ASSETS = Path(__file__).with_name("image_app_assets")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
IMAGE_FORMATS = ("JPEG", "PNG")
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_MASKS = 24
PROFILES = ("adaptive", "multiscale", "dino")


class InvalidImage(ValueError):
    pass


class Busy(RuntimeError):
    pass


def decode_photo(body):
    try:
        with Image.open(BytesIO(body), formats=IMAGE_FORMATS) as raw:
            if raw.width * raw.height > MAX_PIXELS or getattr(raw, "n_frames", 1) != 1:
                raise InvalidImage("Hãy chọn ảnh tĩnh có tối đa 16 megapixel.")
            return ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError, ValueError) as err:
        if isinstance(err, InvalidImage):
            raise
        raise InvalidImage("Không đọc được ảnh. Hãy chọn tệp JPG hoặc PNG hợp lệ.") from err


class TimedPredictor:
    def __init__(self, predictor, sync):
        self.predictor = predictor
        self.name = predictor.name
        self.sync = sync
        self.ms = 0.

    def predict(self, *args):
        self.sync()
        start = perf_counter()
        result = self.predictor.predict(*args)
        self.sync()
        self.ms += (perf_counter() - start) * 1000
        return result


class ImageAnalyzer:
    def __init__(self, device, *, make_detector=None, make_segmenter=Sam2):
        self.device = device
        self.prompts = load_prompts("v3")
        self.make_detector = make_detector or self.real_detector
        self.make_segmenter = make_segmenter
        self.detectors = {}
        self.segmenter = None
        self.lock = Lock()

    def real_detector(self, device, profile):
        if profile == "dino":
            return GroundingDino(device, confidence=.35)
        return candidate_model(device, profile)

    def synchronize(self):
        if self.device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.device)

    def analyze(self, body, profile, use_masks):
        if not self.lock.acquire(blocking=False):
            raise Busy
        try:
            return self.process(body, profile, use_masks)
        finally:
            self.lock.release()

    def process(self, body, profile, use_masks):
        start = perf_counter()
        image = decode_photo(body)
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
        setup = perf_counter()
        image_id = uuid4().hex
        sample = ImageSample(image_id, image_id, Path("uploaded-image"), *image.size)
        timed_detector = TimedPredictor(DisplayFilter(detector), self.synchronize)
        timed_segmenter = TimedPredictor(segmenter, self.synchronize) if segmenter else None
        _, result, masks = run_decoded_sample(sample, image, self.prompts, timed_detector, timed_segmenter,
                                              max_masks=MAX_MASKS if segmenter else None)
        inferred = perf_counter()
        encoded_preview = base64.b64encode(render_preview(image, result.detections, masks)).decode("ascii")
        cap = .35 if profile == "dino" else DISPLAY_CUTOFF
        eligible = {entry.class_id for entry in self.prompts.entries if entry.segmentation_eligible}
        eligible_count = sum(d.class_id in eligible for d in result.detections)
        return {
            "prediction": {**context, **asdict(result), "display_cutoff": cap, "record_id": image_id,
                           "is_mock": detector.name.startswith("MOCK"),
                           "masks": [asdict(mask) for mask in masks],
                           "review_candidate_ids": [d.detection_id for d in result.detections
                                                    if d.label.startswith("no_")],
                           "mask_eligible_count": eligible_count, "mask_limit": MAX_MASKS if use_masks else None,
                           "crop_trace": serializable_trace(detector, result)},
            "preview_jpeg_base64": encoded_preview,
            "timing": {"decode_ms": (decoded-start)*1000, "setup_ms": (setup-decoded)*1000,
                       "detector_ms": timed_detector.ms, "segmenter_ms": timed_segmenter.ms if timed_segmenter else 0.,
                       "render_ms": (perf_counter()-inferred)*1000, "server_work_ms": (perf_counter()-start)*1000,
                       "cold_detector": cold_detector, "cold_segmenter": cold_segmenter},
        }


class ImageRequest(BaseHTTPRequestHandler):
    server_version = "ImageDemo"
    sys_version = ""
    timeout = 25

    def reply(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_reply(self, code, data):
        self.reply(code, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def error_reply(self, code, message):
        self.json_reply(code, {"error": message})

    def local_origin(self):
        values = self.headers.get_all("Host") or []
        if len(values) != 1:
            return False
        host = values[0]
        try:
            address = urlsplit(f"http://{host}")
            localhost = address.hostname in {"localhost", "127.0.0.1"} and host.lower() in {
                address.hostname, f"{address.hostname}:{address.port}"}
        except ValueError:
            return False
        origin = self.headers.get("Origin")
        return localhost and (origin is None or origin == f"http://{host}")

    def do_GET(self):
        if not self.local_origin():
            self.error_reply(HTTPStatus.FORBIDDEN, "Chỉ hỗ trợ truy cập qua localhost.")
            return
        asset = FILES.get(self.path)
        if asset is None:
            self.error_reply(HTTPStatus.NOT_FOUND, "Không tìm thấy trang.")
            return
        name, content_type = asset
        self.reply(HTTPStatus.OK, (ASSETS / name).read_bytes(), content_type)

    def do_POST(self):
        if not self.local_origin():
            self.error_reply(HTTPStatus.FORBIDDEN, "Chỉ hỗ trợ tải ảnh từ trang localhost.")
            return
        path, _, query = self.path.partition("?")
        if path != "/api/analyze":
            self.error_reply(HTTPStatus.NOT_FOUND, "Không tìm thấy API.")
            return
        try:
            parameters = parse_qs(query, strict_parsing=True, max_num_fields=2)
        except ValueError:
            parameters = {}
        profile = parameters.get("profile", [])
        masks = parameters.get("masks", [])
        if len(profile) != 1 or profile[0] not in PROFILES or masks not in (["0"], ["1"]):
            self.error_reply(HTTPStatus.BAD_REQUEST, "Hãy chọn chế độ phân tích hợp lệ.")
            return
        if self.headers.get_content_type() not in {"image/jpeg", "image/png"}:
            self.error_reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Định dạng hỗ trợ là JPG và PNG.")
            return
        lengths = self.headers.get_all("Content-Length") or []
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.error_reply(HTTPStatus.LENGTH_REQUIRED, "Thiếu kích thước ảnh hợp lệ.")
            return
        if len(lengths[0]) > 8 or int(lengths[0]) > MAX_BYTES:
            self.error_reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Dung lượng ảnh tối đa là 12 MB.")
            return
        length = int(lengths[0])
        try:
            body = self.rfile.read(length)
            if not body or len(body) != length:
                raise InvalidImage("Ảnh tải lên chưa đầy đủ.")
            result = self.server.analyzer.analyze(body, profile[0], masks == ["1"])
            self.json_reply(HTTPStatus.OK, result)
        except InvalidImage as error:
            self.error_reply(HTTPStatus.BAD_REQUEST, str(error))
        except Busy:
            self.error_reply(HTTPStatus.SERVICE_UNAVAILABLE, "Đang có ảnh được xử lý. Hãy thử lại sau.")
        except TimeoutError:
            self.error_reply(HTTPStatus.REQUEST_TIMEOUT, "Đã quá thời gian tải ảnh.")
        except Exception as error:
            self.log_error("Analysis failed (%s)", type(error).__name__)
            self.error_reply(HTTPStatus.INTERNAL_SERVER_ERROR, "Phân tích chưa hoàn tất. Hãy thử lại.")


def open_server(port, analyzer):
    server = ThreadingHTTPServer(("127.0.0.1", port), ImageRequest)
    server.analyzer = analyzer
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17070)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    with open_server(args.port, ImageAnalyzer(args.device)) as server:
        print(f"Image analysis ready at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
