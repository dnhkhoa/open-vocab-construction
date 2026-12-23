"""Kiểm thử hợp đồng API bằng model giả (không cần GPU). Chạy từ thư mục gốc project:
  .venv-runtime/bin/python -m unittest api_moi.test_api -v"""
import json, sys, unittest
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Thread

import numpy as np
from PIL import Image
from pycocotools.mask import encode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_server as api
from src.contracts import MaskResult, build_result


class FakeDetector:
    name, metadata = "FAKE", {}
    def predict(self, sample, image, prompts):
        by = {p.label: p for p in prompts.entries}
        w, h = image.size
        rows = []
        if "person" in by:
            rows = [(by["person"], .9, (w*.1, h*.1, w*.4, h*.9), None), (by["person"], .8, (w*.6, h*.1, w*.9, h*.9), None),
                    (by["hardhat"], .8, (w*.2, h*.11, w*.3, h*.2), None), (by["no_hardhat"], .6, (w*.7, h*.11, w*.8, h*.2), None),
                    (by["vest"], .1, (w*.2, h*.3, w*.3, h*.5), None)]
        rows += [(p, .5, (0, 0, w*.2, h*.2), None) for p in prompts.entries if p.class_id >= api.EXTRA_ID]
        return build_result(sample, self.name, rows)


class FakeSam:
    name, metadata = "SAM", {}
    def predict(self, sample, image, boxes):
        out = []
        for b in boxes:
            m = np.zeros((sample.height, sample.width), np.uint8, order="F")
            x1, y1, x2, y2 = map(int, b.bbox_xyxy); m[y1:y2, x1:x2] = 1
            r = encode(m); r["counts"] = r["counts"].decode()
            out.append(MaskResult(b.detection_id, b.class_id, r, .9))
        return tuple(out)


class FakeVest:
    def apply(self, image, states): return states


class Fake(api.Analyzer):
    def make_detector(self, profile): return FakeDetector(), .35
    def make_segmenter(self): return FakeSam()
    def make_vest_check(self): return FakeVest()


def photo(size=(300, 200), fmt="JPEG", rotate=False):
    out = BytesIO(); extra = {}
    if rotate:
        e = Image.Exif(); e[274] = 6; extra["exif"] = e
    Image.new("RGB", size, "#abc").save(out, fmt, **extra); return out.getvalue()


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.server = api.open_server(0, Fake("cpu"))
        Thread(target=self.server.serve_forever, daemon=True).start()
    def tearDown(self):
        self.server.shutdown(); self.server.server_close()
    def call(self, method, path, body=None, headers=None):
        c = HTTPConnection("127.0.0.1", self.server.server_port, timeout=20); c.request(method, path, body, headers or {})
        r = c.getresponse(); data = r.read(); c.close(); return r, data
    def post(self, image, headers=None, **fields):
        b = "XBOUNDX"; body = b""
        for k, v in fields.items(): body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        body += f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="a.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode() + image + f"\r\n--{b}--\r\n".encode()
        r, d = self.call("POST", "/analyze", body, {"Content-Type": f"multipart/form-data; boundary={b}", **(headers or {})})
        return r, json.loads(d)

    def test_accurate_profile(self):
        r, j = self.post(photo(), profile="llmdet_ft_person", prompts='["máy xúc"]', masks="true")
        self.assertEqual(r.status, 200, j)
        self.assertEqual([p["hardhat"] for p in j["persons"]], ["ok", "missing"])
        self.assertTrue(j["persons"][1]["priority"]); self.assertIn("hard hat", j["persons"][1]["reason"])
        self.assertIn("máy xúc", [d["label"] for d in j["detections"]])
        people = [d for d in j["detections"] if d["label"] == "person"]
        self.assertTrue(all(d["person_id"] == d["id"] and d["mask"] for d in people))
        self.assertEqual(len({d["id"] for d in j["detections"]}), len(j["detections"]))
    def test_fast_never_says_missing(self):
        _, j = self.post(photo(), profile="yolo_adaptive", prompts="[]", masks="false")
        self.assertEqual({p[k] for p in j["persons"] for k in ("hardhat", "vest")}, {"ok", "unknown"})
        self.assertTrue(all(d["mask"] is None for d in j["detections"]))
    def test_exif_and_formats(self):
        _, j = self.post(photo(rotate=True), profile="llmdet_ft_person"); self.assertEqual(j["image"], {"width": 200, "height": 300})
        for f in ("PNG", "WEBP"): self.assertEqual(self.post(photo(fmt=f), profile="llmdet_ft_person")[0].status, 200)
    def test_large_photo_is_reduced(self):
        im = api.decode_photo(photo((6000, 4000))); self.assertLessEqual(im.width * im.height, api.MAX_PIXELS)
        self.assertAlmostEqual(im.width / im.height, 1.5, places=2)
    def test_errors(self):
        for kw in ({"profile": "x"}, {"prompts": "{"}, {"prompts": '["cái gì đó"]'}):
            r, j = self.post(photo(), **{"profile": "llmdet_ft_person", **kw}); self.assertEqual(r.status, 400); self.assertTrue(j["error"])
        self.assertEqual(self.post(b"not an image", profile="llmdet_ft_person")[0].status, 400)
    def test_known_prompts_are_not_repeated(self):
        self.assertEqual(api.extra_prompts('["mũ","person","Excavator","máy xúc"]'.encode(), api.load_prompts("v3")).entries[0].text, "excavator")
        self.assertEqual(len(api.extra_prompts('["mũ","person","Excavator","máy xúc"]'.encode(), api.load_prompts("v3")).entries), 1)
    def test_cors_host_and_files(self):
        r, _ = self.call("GET", "/health", headers={"Origin": "null"}); self.assertEqual((r.status, r.headers["Access-Control-Allow-Origin"]), (200, "null"))
        self.assertEqual(self.call("OPTIONS", "/analyze", headers={"Origin": "null"})[0].status, 204)
        r, _ = self.call("GET", "/health", headers={"Origin": "https://evil.example"}); self.assertEqual(r.status, 403)
        self.assertEqual(self.call("GET", "/health", headers={"Host": "evil.example"})[0].status, 403)
        for p in ("/", "/app.js", "/assets/site.svg"): self.assertEqual(self.call("GET", p)[0].status, 200)
        for p in ("/../api_server.py", "/nope.js"): self.assertEqual(self.call("GET", p)[0].status, 404)
    def test_key(self):
        api.os.environ["OVD_API_KEY"] = "test-only"
        try:
            self.assertEqual(self.call("GET", "/health")[0].status, 401)
            self.assertEqual(self.call("GET", "/health", headers={"Authorization": "Bearer test-only"})[0].status, 200)
        finally: del api.os.environ["OVD_API_KEY"]


if __name__ == "__main__":
    unittest.main()
