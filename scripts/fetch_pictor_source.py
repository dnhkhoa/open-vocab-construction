"""Download public author-published Pictor crowd-sourced images by their Drive file IDs."""
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen
import json
import re
import time

from PIL import Image

ROOT = Path("data/raw/source_recovery")
IMAGES_URL = "https://drive.google.com/embeddedfolderview?id=1zDdTd8GVOIGENYVEHGABEFLUqBjnCzeS"
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
LABELS = {"train": "1oZKfeiSKen1QS3nr2CHBrexP-ZK7NT1a", "val": "1qzcNQpjqcy5hCSLOV6BhGtuMltTkdIqv",
          "test": "1bRMw2IxC1LuRyfk3V-i4vee3pY-qjMzo"}


class DriveFolder(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = {}
        self.current = None
        self.title = False

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "flip-entry" in values.get("class", "").split():
            self.current = values.get("id", "").removeprefix("entry-")
        if "flip-entry-title" in values.get("class", "").split():
            self.title = True

    def handle_data(self, data):
        if self.title:
            name = data.strip()
            if re.fullmatch(r"[\w() .-]+\.(jpg|jpeg|png)", name, re.I) and re.fullmatch(r"[\w-]+", self.current):
                if name in self.entries:
                    raise ValueError(f"Duplicate Drive file name: {name}")
                self.entries[name] = self.current
            self.title = False


def fetch(url):
    for delay in (0, 2, 5):
        if delay:
            time.sleep(delay)
        try:
            with urlopen(url, timeout=35) as handle:
                return handle.read()
        except OSError as exc:
            last = exc
    raise last


def save_image(item):
    name, file_id = item
    destination = ROOT / "pictor_images" / name
    if destination.exists():
        with Image.open(destination) as handle:
            handle.verify()
        return
    partial = destination.with_suffix(".part")
    partial.write_bytes(fetch(DRIVE_URL.format(file_id)))
    with Image.open(partial) as handle:
        handle.verify()
    partial.replace(destination)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "pictor_images").mkdir(exist_ok=True)
    (ROOT / "pictor_approach1").mkdir(exist_ok=True)
    index = DriveFolder()
    index.feed(fetch(IMAGES_URL).decode("utf-8"))
    if len(index.entries) != 784:
        raise ValueError(f"Expected research archive's 784 public files, found {len(index.entries)}")
    (ROOT / "pictor_drive_files.json").write_text(json.dumps(index.entries, indent=2) + "\n")
    for split, file_id in LABELS.items():
        leaf = ("valid" if split == "val" else split) + ".txt"
        output = ROOT / "pictor_approach1" / leaf
        if not output.exists():
            data = fetch(DRIVE_URL.format(file_id))
            if not data.startswith(b"image") or b"\t" not in data:
                raise ValueError(f"Invalid label content for {split}")
            output.write_bytes(data)
    failures = []
    def attempt(item):
        try:
            save_image(item)
        except (OSError, ValueError) as exc:
            return f"{item[0]}: {exc}"
        return None
    with ThreadPoolExecutor(max_workers=8) as workers:
        for number, issue in enumerate(workers.map(attempt, index.entries.items()), 1):
            if issue:
                failures.append(issue)
            if number % 100 == 0 or number == len(index.entries):
                print(f"Pictor {number}/{len(index.entries)} processed, {len(failures)} errors", flush=True)
    if failures:
        raise RuntimeError("\n".join(failures))


if __name__ == "__main__":
    main()
