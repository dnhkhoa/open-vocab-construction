"""Recreate the read-only validation image tree from the verified originals ZIP."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .dataset import load_manifest, read_image, safe_path

ARCHIVE_SHA256 = "1d4613bf25e9e0f81c3309b236944eb5d194ce5eece3f922f427c78e9876f203"


def restore(archive, target):
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Originals ZIP checksum mismatch")
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        directory = Path(temp) / "data"
        directory.mkdir()
        with ZipFile(archive) as bundle:
            for member in bundle.namelist():
                safe_path(directory, member)
            bundle.extractall(directory)
        samples = load_manifest(directory / "manifest.csv", verify_hashes=True)
        if len(samples) != 272:
            raise ValueError("Unexpected validation image count")
        for sample in samples:
            read_image(sample)
        directory.rename(target)
    return len(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(f"Verified and extracted {restore(args.archive, args.target)} original images")
