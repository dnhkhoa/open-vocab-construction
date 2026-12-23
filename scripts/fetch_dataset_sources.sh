#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
raw="$PWD/data/raw/source_recovery"
mkdir -p "$raw" "$PWD/.cache/kaggle_anonymous"
export UV_CACHE_DIR="$PWD/.cache/uv"
export KAGGLEHUB_CACHE="$raw/kaggle"
export KAGGLE_CONFIG_DIR="$PWD/.cache/kaggle_anonymous"
uv run --isolated --no-project --with kagglehub==1.0.3 python -c 'import kagglehub; print(kagglehub.dataset_download("snehilsanyal/construction-site-safety-image-dataset-roboflow/versions/3"))'
archive="$raw/construction-ppe-official.zip"
if [[ ! -f "$archive" ]]; then
  curl -fsSL --retry 2 -o "$archive.part" \
    'https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip'
  mv "$archive.part" "$archive"
fi
printf '%s  %s\n' 'e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232' "$archive" | sha256sum -c
p=.venv-runtime/bin/python
"$p" - "$archive" "$raw/ultralytics_20261103" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

archive, destination = map(Path, sys.argv[1:])
if not destination.exists():
    with TemporaryDirectory(dir=destination.parent) as folder, ZipFile(archive) as bundle:
        temp = Path(folder)
        staged = temp / "archive"
        staged.mkdir()
        for info in bundle.infolist():
            if not (staged / info.filename).resolve().is_relative_to(staged):
                raise ValueError(f"Unsafe archive path: {info.filename}")
        bundle.extractall(staged)
        staged.rename(destination)
PY
"$p" scripts/fetch_pictor_source.py
