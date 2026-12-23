"""API cho giao diện mới (GET /health, POST /analyze) và phục vụ luôn các file giao diện.

Dùng lại nguyên model, prompt, ngưỡng và quy tắc theo người của upgrade_app.py; file này chỉ đổi định dạng vào/ra.
Chỉ lắng nghe 127.0.0.1, truy cập qua SSH tunnel. Chạy từ thư mục gốc của project:
  .venv-runtime/bin/python api_moi/api_server.py --port 17080 --warm
Đặt biến môi trường OVD_API_KEY nếu muốn bắt buộc khóa truy cập.
"""
import argparse
import hmac
import json
import os
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPGRADE_APP = ROOT / "outputs/claude_major_upgrade_20261210T1140Z/app"
WEB = HERE / "web"
sys.path[:0] = [str(ROOT), str(UPGRADE_APP)]

from PIL import Image, ImageOps  # noqa: E402

from src.config import load_prompts  # noqa: E402
from src.contracts import ImageSample, Prompt, PromptSet  # noqa: E402
from src.pipeline import run_decoded_sample  # noqa: E402

MAX_BYTES = 21 * 1024 * 1024        # giao diện giới hạn ảnh 20 MB
MAX_PIXELS = 16_000_000             # như app cũ; ảnh lớn hơn được thu nhỏ, giao diện tự đổi tọa độ
HARD_PIXELS = 100_000_000
MAX_MASKS = 24
MAX_EXTRA = 8
EXTRA_ID = 1000                     # class_id của các vật thể người dùng gõ thêm
FAST_DISPLAY = .25
PROFILES = {"llmdet_ft_person": "llmdet_ft_person", "yolo_adaptive": "adaptive"}   # id giao diện -> profile cũ
STATE = {"has_ppe": "ok", "missing_candidate": "missing", "insufficient_evidence": "unknown"}
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}
VI_EN = {
    "máy xúc": "excavator", "máy đào": "excavator", "xe tải": "truck", "xe ben": "dump truck", "xe bồn": "tank truck",
    "xe trộn bê tông": "concrete mixer truck", "cần cẩu": "crane", "xe cẩu": "crane truck", "cẩu tháp": "tower crane",
    "xe nâng": "forklift", "xe ủi": "bulldozer", "máy ủi": "bulldozer", "xe lu": "road roller", "ô tô": "car",
    "xe hơi": "car", "xe máy": "motorcycle", "thang": "ladder", "cái thang": "ladder", "giàn giáo": "scaffolding",
    "dây an toàn": "safety harness", "đai an toàn": "safety harness", "bình chữa cháy": "fire extinguisher",
    "biển báo": "warning sign", "rào chắn": "safety barrier", "hàng rào": "fence", "cọc tiêu": "traffic safety cone",
    "ống thép": "steel pipe", "cốt thép": "steel rebar", "gạch": "bricks", "bao xi măng": "cement bag",
    "gỗ": "wooden planks", "điện thoại": "mobile phone", "túi xách": "bag", "ba lô": "backpack", "cái xẻng": "shovel",
    "xẻng": "shovel", "xe rùa": "wheelbarrow", "xe cút kít": "wheelbarrow", "máy khoan": "drill", "máy hàn": "welding machine",
}
VI_KNOWN = {"người", "công nhân", "mũ", "mũ bảo hộ", "nón bảo hộ", "áo phản quang", "giày", "giày bảo hộ", "găng tay",
            "kính", "kính bảo hộ", "khẩu trang", "máy công trình", "phương tiện"}


class BadRequest(ValueError):
    pass


def decode_photo(body):
    try:
        with Image.open(BytesIO(body), formats=("JPEG", "PNG", "WEBP")) as raw:
            if raw.width * raw.height > HARD_PIXELS or getattr(raw, "n_frames", 1) != 1:
                raise BadRequest("Choose a still photo under 100 megapixels.")
            image = ImageOps.exif_transpose(raw).convert("RGB")
    except BadRequest:
        raise
    except (OSError, Image.DecompressionBombError, SyntaxError, ValueError) as err:
        raise BadRequest("The JPG, PNG or WebP photo could not be read.") from err
    pixels = image.width * image.height
    if pixels > MAX_PIXELS:
        k = (MAX_PIXELS / pixels) ** .5
        image = image.resize((max(1, int(image.width * k)), max(1, int(image.height * k))), Image.LANCZOS)
    return image


def parse_multipart(content_type, body):
    match = re.search(r'boundary="?([^";]+)"?', content_type or "")
    if not (content_type or "").lower().startswith("multipart/form-data") or not match:
        raise BadRequest("The request must be multipart/form-data.")
    fields = {}
    for part in (b"\r\n" + body).split(b"\r\n--" + match[1].encode("latin-1"))[1:]:
        if part.startswith(b"--"):
            break
        head, sep, data = part.partition(b"\r\n\r\n")
        name = re.search(rb'[;\s]name="([^"]*)"', head)
        if sep and name:
            fields[name[1].decode("utf-8", "replace")] = data
    return fields


def extra_prompts(raw, base):
    """Chuỗi JSON của giao diện -> Prompt tiếng Anh. Nhãn trả về giữ nguyên chữ người dùng gõ."""
    try:
        words = json.loads(raw.decode("utf-8")) if raw else []
    except ValueError as err:
        raise BadRequest("prompts must be a JSON list.") from err
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        raise BadRequest("prompts must be a list of strings.")
    known = {p.label.lower().replace("_", " ") for p in base.entries} | {p.text.lower() for p in base.entries} | VI_KNOWN
    out, seen = [], set()
    for word in words:
        word = " ".join(word.split())
        text = VI_EN.get(word.lower(), word.lower()).strip(" .")
        if not text or word.lower() in known or text in known or text in seen:
            continue                # đã nằm trong bộ prompt chuẩn hoặc bị lặp
        if not text.isascii():
            raise BadRequest(f'"{word}" is not in the dictionary. Type it in English, for example excavator.')
        if len(text) > 60:
            raise BadRequest("Each object can have up to 60 characters.")
        seen.add(text)
        out.append(Prompt(EXTRA_ID + len(out), word, text, True))
    if len(out) > MAX_EXTRA:
        raise BadRequest(f"You can search for up to {MAX_EXTRA} extra objects at a time.")
    return PromptSet("extra", tuple(out))


class Combined:
    """Lượt chuẩn giữ nguyên bộ prompt v3 đã đánh giá; vật thể gõ thêm chạy ở lượt riêng để không làm lệch điểm."""

    def __init__(self, detector, base, extra, display):
        self.detector, self.base, self.extra, self.display = detector, base, extra, display
        self.name = detector.name
        self.evidence = ()          # mọi box của lượt chuẩn, dùng cho trạng thái theo người

    def predict(self, sample, image, prompts):
        from dataclasses import replace
        result = self.detector.predict(sample, image, self.base)
        self.evidence = result.detections
        found = result.detections
        if self.extra.entries:
            child = ImageSample(sample.image_id, sample.record_id + "-extra", sample.path, sample.width, sample.height)
            # Kèm bộ prompt chuẩn để các nhãn cạnh tranh; nếu không, người dễ bị gán thành "thang", "máy xúc"...
            joint = PromptSet("extra", self.base.entries + self.extra.entries)
            found += tuple(d for d in self.detector.predict(child, image, joint).detections if d.class_id >= EXTRA_ID)
        return replace(result, detections=tuple(d for d in found if d.confidence >= self.display))


def polygons(rle, tolerance=.0015):
    """RLE của SAM 2 -> danh sách đa giác (viền ngoài), theo pixel ảnh."""
    import cv2
    import numpy as np
    from pycocotools.mask import decode

    bitmap = np.ascontiguousarray(decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}))
    contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if not contours:
        return None
    smallest = max(4., cv2.contourArea(contours[0]) * .01)
    out = []
    for contour in contours[:12]:
        if cv2.contourArea(contour) < smallest:
            break
        points = cv2.approxPolyDP(contour, max(.5, tolerance * cv2.arcLength(contour, True)), True)[:, 0, :]
        if len(points) >= 3:
            out.append([[int(x), int(y)] for x, y in points])
    return out or None


def reason_en(person, fast):
    parts = []
    for key, thing, where in (("hardhat", "hard hat", "head"), ("vest", "safety vest", "torso")):
        v = person[key]
        state, why = v["state"], v["reason"]
        if state == "missing_candidate":
            text = f"No {thing} seen on the {where}"
            if v.get("priority") == "high":
                text += f"; the model also sees signs of no {thing}"
        elif state == "insufficient_evidence":
            if fast and v.get("fast_missing"):
                text = f"No {thing} found, but Fast mode does not report missing PPE"
            elif "conflict" in why:
                text = f"The two {thing} checks disagree"
            else:
                causes = [en for old, en in (("shared", f"the {thing} is between two people"), ("weak", f"weak {thing} evidence"),
                                             ("too small", "the person is too small"), ("occluded", f"the {where} is covered")) if old in why]
                text = f"Unclear {thing}" + (": " + ", ".join(causes) if causes else "")
        else:
            continue
        parts.append(text)
    return ". ".join(parts) + "." if parts else ""


def to_ui(image, detections, masks, states, fast, model, ms):
    """Kết quả nội bộ -> JSON mà adapt() trong api.js đọc."""
    owner = {}
    for p in states:
        owner[p["person_id"]] = p["person_id"]
        for key in ("hardhat", "vest"):
            for link in ("evidence_id", "no_box_id"):
                if p[key].get(link):
                    owner.setdefault(p[key][link], p["person_id"])
    shapes = {m.detection_id: polygons(m.segmentation) for m in masks}
    box = lambda b: [round(float(v), 1) for v in b]   # noqa: E731
    return {
        "image": {"width": image.width, "height": image.height},
        "persons": [{"id": p["person_id"], "box": box(p["bbox_xyxy"]), "score": round(p["person_score"], 4),
                     "hardhat": STATE[p["hardhat"]["state"]], "vest": STATE[p["vest"]["state"]],
                     "priority": any(p[k].get("priority") == "high" for k in ("hardhat", "vest")),
                     "reason": reason_en(p, fast)} for p in states],
        "detections": [{"id": d.detection_id, "label": d.label, "score": round(d.confidence, 4), "box": box(d.bbox_xyxy),
                        "person_id": owner.get(d.detection_id), "mask": shapes.get(d.detection_id)} for d in detections],
        "model": model, "timing_ms": round(ms, 1),
    }


class Analyzer:
    def __init__(self, device):
        self.device = device
        self.base = load_prompts("v3")
        self.detectors, self.segmenter, self.vest_check = {}, None, None
        self.lock = Lock()

    # Ba hàm nạp model tách riêng để kiểm thử thay được.
    def make_detector(self, profile):
        from ovd_upgrade import CONFIG, HFGroundedDetector
        from src.ppe_roi_run import candidate_model
        old = PROFILES[profile]
        if old == "adaptive":
            return candidate_model(self.device, old), FAST_DISPLAY
        spec = CONFIG["app_profiles"][old]
        return HFGroundedDetector(self.device, spec["detector"]), spec["display"]

    def make_segmenter(self):
        from src.models import Sam2
        return Sam2(self.device)

    def make_vest_check(self):
        from ovd_upgrade import VestCropCheck
        return VestCropCheck(self.device)

    def warm(self):
        blank = Image.new("RGB", (640, 480), "#889")
        for profile in PROFILES:
            self.run(blank, profile, PromptSet("extra", ()), True)
        self.segmenter = self.segmenter or self.make_segmenter()
        self.vest_check = self.vest_check or self.make_vest_check()

    def analyze(self, body, profile, raw_prompts, use_masks):
        if profile not in PROFILES:
            raise BadRequest("Unknown analysis mode.")
        extra = extra_prompts(raw_prompts, self.base)
        image = decode_photo(body)
        # Giao diện có thể hủy rồi gửi lại, nên chờ lượt trước thay vì báo bận ngay.
        if not self.lock.acquire(timeout=50):
            raise TimeoutError
        try:
            return self.run(image, profile, extra, use_masks)
        finally:
            self.lock.release()

    def run(self, image, profile, extra, use_masks):
        from ovd_upgrade import person_ppe_states, set_priority
        start = perf_counter()
        if profile not in self.detectors:
            self.detectors[profile] = self.make_detector(profile)
        detector, display = self.detectors[profile]
        if use_masks and self.segmenter is None:
            self.segmenter = self.make_segmenter()
        fast = PROFILES[profile] == "adaptive"
        name = uuid4().hex[:12]
        sample = ImageSample(name, name, Path("uploaded-image"), *image.size)
        combined = Combined(detector, self.base, extra, display)
        prompts = PromptSet(self.base.version, self.base.entries + extra.entries)
        _, result, masks = run_decoded_sample(sample, image, prompts, combined, self.segmenter if use_masks else None,
                                              max_masks=MAX_MASKS if use_masks else None)
        if fast:
            # Quy tắc theo người chỉ được chỉnh và đo với LLMDet. Với YOLO chỉ nhận bằng chứng dương, không kết luận thiếu.
            states = person_ppe_states(combined.evidence, {"s_person": FAST_DISPLAY})
            for p in states:
                for key in ("hardhat", "vest"):
                    if p[key]["state"] == "missing_candidate":
                        p[key].update(state="insufficient_evidence", priority=None, fast_missing=True)
        else:
            states = person_ppe_states(combined.evidence)
            if states:
                if self.vest_check is None:
                    self.vest_check = self.make_vest_check()
                self.vest_check.apply(image, states)
                set_priority(states)
        return to_ui(image, result.detections, masks, states, fast, detector.name, (perf_counter() - start) * 1000)


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version, timeout = "OVD", "", 60

    def allowed(self):
        """Host phải là máy cục bộ; Origin phải là file mở trực tiếp ('null') hoặc trang localhost."""
        local = {"localhost", "127.0.0.1"}
        try:
            host = urlsplit("http://" + self.headers.get("Host", "")).hostname
            origin = self.headers.get("Origin")
            return host in local and (origin in (None, "null") or urlsplit(origin).hostname in local)
        except ValueError:
            return False

    def authorized(self):
        key = os.environ.get("OVD_API_KEY", "")
        return not key or hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {key}".encode())

    def reply(self, code, body=b"", kind="application/json"):
        self.send_response(code)
        origin = self.headers.get("Origin")
        if origin and self.allowed():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json(self, code, data):
        self.reply(code, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def fail(self, code, message):
        self.close_connection = True
        self.json(code, {"error": message})

    def do_OPTIONS(self):
        self.reply(HTTPStatus.NO_CONTENT if self.allowed() else HTTPStatus.FORBIDDEN)

    def do_GET(self):
        if not self.allowed():
            return self.fail(HTTPStatus.FORBIDDEN, "Only localhost access is supported.")
        path = urlsplit(self.path).path
        if path == "/health":
            if not self.authorized():
                return self.fail(HTTPStatus.UNAUTHORIZED, "The access key is not correct.")
            return self.json(HTTPStatus.OK, {"status": "ok", "device": self.server.analyzer.device,
                                             "loaded": sorted(self.server.analyzer.detectors)})
        target = (WEB / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if WEB not in target.parents or target.suffix not in TYPES or not target.is_file():
            return self.fail(HTTPStatus.NOT_FOUND, "Page not found.")
        self.reply(HTTPStatus.OK, target.read_bytes(), TYPES[target.suffix])

    def do_POST(self):
        if not self.allowed():
            return self.fail(HTTPStatus.FORBIDDEN, "Only localhost access is supported.")
        if not self.authorized():
            return self.fail(HTTPStatus.UNAUTHORIZED, "The access key is not correct.")
        if urlsplit(self.path).path != "/analyze":
            return self.fail(HTTPStatus.NOT_FOUND, "API not found.")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            return self.fail(HTTPStatus.LENGTH_REQUIRED, "The photo size is missing.")
        if int(length) > MAX_BYTES:
            return self.fail(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The photo is larger than 20 MB.")
        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise BadRequest("The upload was incomplete.")
            fields = parse_multipart(self.headers.get("Content-Type"), body)
            if not fields.get("image"):
                raise BadRequest("The image field is missing.")
            result = self.server.analyzer.analyze(
                fields["image"], fields.get("profile", b"llmdet_ft_person").decode("utf-8", "replace"),
                fields.get("prompts", b""), fields.get("masks", b"true").strip().lower() in (b"true", b"1"))
            self.json(HTTPStatus.OK, result)
        except BadRequest as err:
            self.fail(HTTPStatus.BAD_REQUEST, str(err))
        except TimeoutError:
            self.fail(HTTPStatus.SERVICE_UNAVAILABLE, "The server is busy. Try again shortly.")
        except Exception:
            import traceback
            traceback.print_exc()
            self.fail(HTTPStatus.INTERNAL_SERVER_ERROR, "The analysis did not finish. See the server log.")


def open_server(port, analyzer):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.analyzer = analyzer
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17080)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    parser.add_argument("--warm", action="store_true", help="nạp sẵn mọi model trước khi nhận ảnh")
    args = parser.parse_args()
    analyzer = Analyzer(args.device)
    if args.warm:
        analyzer.warm()
    with open_server(args.port, analyzer) as server:
        print(f"API san sang: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
