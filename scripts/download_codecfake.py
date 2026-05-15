"""
Download CodecFake (Xie et al. 2024) eval-only subsets from Zenodo.

Defaults to C7 (unseen-codec eval, ~5-6 GB) — the most useful single subset
for testing generalisation to codecs the model wasn't trained on.

Usage:
    python scripts/download_codecfake.py                  # C7 only (default)
    python scripts/download_codecfake.py --subset A1      # smoke test (~1.6 GB)
    python scripts/download_codecfake.py --subset all     # full eval (~37.8 GB)
    python scripts/download_codecfake.py --subset C1,C2   # custom selection

Labels are bundled in the train record's train_split.zip, not the test
records — script grabs the label archive too so the adapter can resolve
spoof/bonafide per filename.

Source: https://github.com/xieyuankun/Codecfake
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

# Zenodo record + filenames per subset.
# Each subset may map to multiple files (multi-volume split archives).
# Sizes (uncompressed-ish, approximate):
#   A1=1.58GB  A2=2.06GB  A3=7.39GB
#   C1=4.03GB  C2=4.17GB  C3=4.31GB  C4=4.65GB  C5=4.66GB  C6=4.92GB
#   C7=~31GB (7-part split: C7_split.zip + C7_split.z01..z06)
_SUBSETS: dict[str, tuple[str, list[str]]] = {
    "A1": ("13838823", ["A1.zip"]),
    "A2": ("13838823", ["A2.zip"]),
    "A3": ("13838823", ["A3.zip"]),
    "C1": ("13838823", ["C1.zip"]),
    "C2": ("13838823", ["C2.zip"]),
    "C3": ("13838823", ["C3.zip"]),
    "C4": ("13838823", ["C4.zip"]),
    "C5": ("13838823", ["C5.zip"]),
    "C6": ("13838823", ["C6.zip"]),
    "C7": ("11125029", [
        "C7_split.zip",
        "C7_split.z01", "C7_split.z02", "C7_split.z03",
        "C7_split.z04", "C7_split.z05", "C7_split.z06",
    ]),
}
_LABEL_ARCHIVE = ("13838106", "label.zip")

_OUT_ROOT = Path("data/CodecFake")


def _zenodo_url(record_id: str, filename: str) -> str:
    return f"https://zenodo.org/records/{record_id}/files/{filename}"


def _download(url: str, dest: Path) -> None:
    """Stream download with resume support and progress print."""
    if dest.exists():
        print(f"  exists, skipping: {dest.name}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    resume = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url)
    if resume:
        req.add_header("Range", f"bytes={resume}-")
        print(f"  resuming at {resume / 1e9:.2f} GB")

    with urllib.request.urlopen(req) as resp, tmp.open("ab") as f:
        total = int(resp.headers.get("Content-Length", 0)) + resume
        downloaded = resume
        chunk = 1 << 20  # 1 MB
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            f.write(buf)
            downloaded += len(buf)
            pct = (downloaded / total * 100) if total else 0
            print(
                f"  {dest.name}: {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB ({pct:.1f}%)",
                end="\r", flush=True,
            )
    print()
    tmp.rename(dest)


def _parse_subsets(arg: str) -> list[str]:
    if arg == "all":
        return list(_SUBSETS.keys())
    names = [s.strip().upper() for s in arg.split(",")]
    unknown = [s for s in names if s not in _SUBSETS]
    if unknown:
        print(f"ERROR: unknown subset(s): {unknown}", file=sys.stderr)
        print(f"Valid: {list(_SUBSETS.keys())} or 'all'", file=sys.stderr)
        sys.exit(1)
    return names


def main() -> None:
    p = argparse.ArgumentParser(description="Download CodecFake (Xie et al.) eval subsets")
    p.add_argument(
        "--subset",
        default="A1",
        help=(
            "Comma-separated subsets (A1-A3, C1-C7) or 'all'. Default: A1 "
            "(smoke test, ~1.6 GB). C7 is a ~31 GB 7-part split archive."
        ),
    )
    p.add_argument(
        "--out_dir",
        default=str(_OUT_ROOT),
        help=f"Destination directory (default: {_OUT_ROOT})",
    )
    p.add_argument(
        "--skip_labels",
        action="store_true",
        help="Skip downloading label.zip (~4.7 MB metadata archive)",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    subsets = _parse_subsets(args.subset)

    print(f"Downloading {len(subsets)} subset(s) to {out_dir}: {subsets}\n")

    for name in subsets:
        record_id, filenames = _SUBSETS[name]
        for filename in filenames:
            url = _zenodo_url(record_id, filename)
            print(f"[{name}] {url}")
            _download(url, out_dir / filename)

    if not args.skip_labels:
        record_id, filename = _LABEL_ARCHIVE
        print(f"\n[labels] {_zenodo_url(record_id, filename)}")
        _download(_zenodo_url(record_id, filename), out_dir / filename)

    print(f"\nDone. Files in {out_dir}/")
    print("Next: unzip subset archives, then write adapter against label/*.txt files.")


if __name__ == "__main__":
    main()
