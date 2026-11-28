"""Download MOT17 and unpack only what this project uses.

    python -m src.data.download                      # download (5.5 GB) and unpack
    python -m src.data.download --zip path/MOT17.zip # unpack a zip that was downloaded by hand

MOT17 is licensed CC BY-NC-SA 3.0 (motchallenge.net): non-commercial use, with attribution,
and anything built from it shared under the same licence. It is never committed to git.

The zip holds every sequence three times (DPM, FRCNN, SDP), with the same images and the same
ground truth; only the public detections differ, and they are not used here. Only the FRCNN
copy of the 7 training sequences is unpacked: the test sequences have no public ground truth.
That keeps about a third of the zip on disk.
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL = "https://motchallenge.net/data/MOT17.zip"
DEFAULT_ZIP = Path("data/raw/MOT17.zip")
DEFAULT_OUT = Path("data/raw")
COPY = "FRCNN"


def download(url: str, target: Path, chunk: int = 1 << 20) -> Path:
    """Download with resume: a broken download continues where it stopped."""
    target.parent.mkdir(parents=True, exist_ok=True)
    done = target.stat().st_size if target.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (fixed https URL)
        if done and response.status != 206:
            done = 0  # the server ignored the range: start again
        mode = "ab" if done else "wb"
        total = done + int(response.headers.get("Content-Length", 0))
        with open(target, mode) as out:
            while block := response.read(chunk):
                out.write(block)
                done += len(block)
                if total:
                    print(f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    return target


def wanted(member: str) -> bool:
    """Keep `.../train/MOT17-XX-FRCNN/` + `seqinfo.ini`, `gt/...` or `img1/...`; nothing else."""
    parts = PurePosixPath(member).parts
    if "train" not in parts:
        return False
    rest = parts[parts.index("train") + 1 :]
    if len(rest) < 2 or not rest[0].endswith(f"-{COPY}"):
        return False
    return rest[1] == "seqinfo.ini" or (rest[1] in ("gt", "img1") and len(rest) == 3)


def unpack(zip_path: Path, out_dir: Path) -> int:
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith("/") or not wanted(member):
                continue
            archive.extract(member, out_dir)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, default=None, help="use a zip downloaded by hand")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    zip_path = args.zip or DEFAULT_ZIP
    if not zip_path.exists():
        print(f"downloading {URL} to {zip_path}")
        download(URL, zip_path)
    count = unpack(zip_path, args.out)
    print(f"unpacked {count} files to {args.out / 'MOT17' / 'train'}")


if __name__ == "__main__":
    main()
