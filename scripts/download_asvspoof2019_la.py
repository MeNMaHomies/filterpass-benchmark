"""
Download ASVspoof 2019 LA from Kaggle, extract eval split only.

Source: https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset

Kaggle ships this dataset as one big zip (~8 GB). We download once, then
extract only the eval paths to disk (skip train + dev to save ~6 GB).

Prereqs:
    pip install kaggle
    Place kaggle.json at:
        Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json
        Linux/Mac: ~/.kaggle/kaggle.json

Usage:
    python scripts/download_asvspoof2019_la.py
    python scripts/download_asvspoof2019_la.py --include_dev
    python scripts/download_asvspoof2019_la.py --keep_zip   # don't delete the source zip
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

_DATASET = "awsaf49/asvpoof-2019-dataset"
_ZIP_NAME = "asvpoof-2019-dataset.zip"
_DEFAULT_OUT = Path("data/ASVspoof2019_LA")

# Path prefixes inside the dataset zip — double-nested (LA/LA/...).
_EVAL_PREFIXES = (
    "LA/LA/ASVspoof2019_LA_eval/",
    "LA/LA/ASVspoof2019_LA_cm_protocols/",
    "LA/LA/ASVspoof2019_LA_asv_protocols/",
    "LA/LA/ASVspoof2019_LA_asv_scores/",
)
_DEV_PREFIX = "LA/LA/ASVspoof2019_LA_dev/"


def _download_zip(out_dir: Path) -> Path:
    zip_path = out_dir / _ZIP_NAME
    if zip_path.exists():
        print(f"Zip already present, skipping download: {zip_path}")
        return zip_path

    print(f"Downloading {_DATASET} to {out_dir}/ ...")
    cmd = ["kaggle", "datasets", "download", "-d", _DATASET, "-p", str(out_dir)]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("ERROR: kaggle CLI failed. Check auth (~/.kaggle/kaggle.json).", file=sys.stderr)
        sys.exit(1)

    if not zip_path.exists():
        print(f"ERROR: expected {zip_path} after download but not found.", file=sys.stderr)
        sys.exit(1)
    return zip_path


def _extract_selected(zip_path: Path, out_dir: Path, prefixes: tuple[str, ...]) -> int:
    extracted = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        selected = [m for m in members if m.startswith(prefixes)]
        print(f"Extracting {len(selected)} / {len(members)} entries to {out_dir}/ ...")
        for i, m in enumerate(selected, 1):
            zf.extract(m, out_dir)
            if i % 500 == 0 or i == len(selected):
                print(f"  {i}/{len(selected)}", end="\r", flush=True)
            extracted += 1
        print()
    return extracted


def main() -> None:
    p = argparse.ArgumentParser(description="Download ASVspoof 2019 LA eval from Kaggle")
    p.add_argument("--out_dir", default=str(_DEFAULT_OUT))
    p.add_argument(
        "--include_dev",
        action="store_true",
        help="Also extract dev split (~25k flacs, ~1 GB more)",
    )
    p.add_argument(
        "--keep_zip",
        action="store_true",
        help="Keep the source zip after extraction (default: delete to save disk)",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = _download_zip(out_dir)

    prefixes = _EVAL_PREFIXES
    if args.include_dev:
        prefixes = prefixes + (_DEV_PREFIX,)

    n = _extract_selected(zip_path, out_dir, prefixes)
    print(f"\nExtracted {n} files to {out_dir}/")

    if not args.keep_zip:
        zip_path.unlink()
        print(f"Removed source zip: {zip_path}")
    else:
        print(f"Kept source zip: {zip_path}")


if __name__ == "__main__":
    main()
