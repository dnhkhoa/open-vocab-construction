from base64 import b64decode
from collections import Counter
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Thread
import unittest

from PIL import Image

from src.contracts import MaskResult, build_result
from src.image_app import Busy, ImageAnalyzer, InvalidImage, MAX_MASKS, decode_photo, open_server


def photo_bytes(file_format="PNG", rotate=False):
    image = Image.new("RGB", (20, 12), "#cbd9c1")
    options = {}
    if rotate:
        exif = Image.Exif()
        exif[274] = 6
        options["exif"] = exif
    data = BytesIO()
    image.save(data, format=file_format, **options)
    return data.getvalue()


class FakeDetector:
    metadata = {}
    name = "MOCK_IMAGE_APP"

    def predict(self, sample, image, prompts):
        people = tuple((prompts.entries[0], .97 - i / 100, (2, 2, 15, 9), None)
                       for i in range(MAX_MASKS+2))
        negative = next(entry for entry in prompts.entries if entry.label == "no_vest")
        return build_result(sample, self.name, (*people, (negative, .9, (2, 2, 15, 8), None)))


class FakeSegmenter:
    name = "MOCK_SAM2"
    metadata = {}

    def predict(self, sample, image, boxes):
        import numpy as np
        from pycocotools.mask import encode

        rle = encode(np.ones((sample.height, sample.width), dtype=np.uint8, order="F"))
        rle["counts"] = rle["counts"].decode("ascii")
        return tuple(MaskResult(b.detection_id, b.class_id, rle, .99) for b in boxes)


class ImageAnalyzerTest(unittest.TestCase):
    def setUp(self):
        self.loads = Counter()

        def detector(device, profile):
            self.loads[profile] += 1
            return FakeDetector()

        def segmenter(device):
            self.loads["sam2"] += 1
            return FakeSegmenter()

        self.app = ImageAnalyzer("cpu", make_detector=detector, make_segmenter=segmenter)

    def test_jpeg_exif_and_png_decode(self):
        self.assertEqual(decode_photo(photo_bytes()).size, (20, 12))
        self.assertEqual(decode_photo(photo_bytes("JPEG", rotate=True)).size, (12, 20))
        with self.assertRaises(InvalidImage):
            decode_photo(b"not an image")
        with self.assertRaises(InvalidImage):
            decode_photo(photo_bytes("GIF"))

    def test_warm_reuse_and_optional_mask_linking(self):
        first = self.app.analyze(photo_bytes(), "adaptive", False)
        second = self.app.analyze(photo_bytes(), "adaptive", True)
        third = self.app.analyze(photo_bytes(), "adaptive", True)
        self.assertEqual(self.loads, {"adaptive": 1, "sam2": 1})
        self.assertTrue(first["timing"]["cold_detector"])
        self.assertFalse(second["timing"]["cold_detector"])
        self.assertTrue(second["timing"]["cold_segmenter"])
        self.assertFalse(third["timing"]["cold_segmenter"])
        pred = third["prediction"]
        self.assertEqual(len(first["prediction"]["masks"]), 0)
        self.assertEqual(len(pred["review_candidate_ids"]), 1)
        self.assertEqual(len(pred["detections"]), MAX_MASKS+3)
        self.assertEqual(len(pred["masks"]), MAX_MASKS)
        expected = {d["detection_id"] for d in pred["detections"][:MAX_MASKS]}
        self.assertEqual({m["detection_id"] for m in pred["masks"]}, expected)
        self.assertTrue(expected.isdisjoint(pred["review_candidate_ids"]))
        with Image.open(BytesIO(b64decode(third["preview_jpeg_base64"]))) as preview:
            self.assertEqual((preview.format, preview.size), ("JPEG", (20, 12)))

    def test_request_refuses_concurrent_inference(self):
        with self.app.lock:
            with self.assertRaises(Busy):
                self.app.analyze(photo_bytes(), "adaptive", False)
        self.assertTrue(self.app.analyze(photo_bytes(), "adaptive", False)["prediction"]["detections"])

    def test_local_api_matches_protocol(self):
        with open_server(0, self.app) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
            thread.start()
            try:
                def request(method, path, data=None, headers=None):
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    try:
                        conn.request(method, path, data, headers or {})
                        resp = conn.getresponse()
                        return resp.status, resp.read()
                    finally:
                        conn.close()

                self.assertIn("Phân tích ảnh".encode(), request("GET", "/")[1])
                route = "/api/analyze?profile=adaptive&masks=0"
                photo = {"Content-Type": "image/png"}
                self.assertEqual(request("POST", route, b"invalid", photo)[0], 400)
                self.assertEqual(request("POST", route, b"x", {"Content-Type": "video/mp4"})[0], 415)
                self.assertEqual(request("POST", route, b"x", {**photo, "Content-Length": "99999999"})[0], 413)
                self.assertEqual(request("POST", route, b"x", {**photo, "Origin": "https://example.com"})[0], 403)
                code, raw = request("POST", route, photo_bytes(), photo)
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(raw)["prediction"]["is_mock"])
            finally:
                server.shutdown()
                thread.join()
