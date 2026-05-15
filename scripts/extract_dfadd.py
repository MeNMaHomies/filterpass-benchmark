"""
One-time extraction of DFADD test split parquet → flac files + meta.csv.

Run after:
    hf download isjwdu/DFADD --repo-type dataset \\
        --include "data/test-*.parquet" --local-dir data/DFADD

Produces:
    data/DFADD/test_flac/*.flac
    data/DFADD/test_meta.csv      columns: file, label, method
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

DFADD_ROOT = Path("data/DFADD")
PARQUET_DIR = DFADD_ROOT / "data"
FLAC_DIR = DFADD_ROOT / "test_flac"
META_CSV = DFADD_ROOT / "test_meta.csv"

_METHOD_ALIASES = {
    "gradtts": "GradTTS",
    "matcha": "MatchaTTS",
    "matchatts": "MatchaTTS",
    "naturalspeech2": "NaturalSpeech2",
    "pflow": "PFlowTTS",
    "pflowtts": "PFlowTTS",
    "styletts2": "StyleTTS2",
}


def _extract_method(filename: str) -> str:
    """Last underscore-token before extension, normalised to canonical name."""
    stem = Path(filename).stem
    tail = stem.rsplit("_", 1)[-1].lower()
    return _METHOD_ALIASES.get(tail, "bonafide")


def _normalise_label(raw) -> str:
    """Parquet may store label as int (0/1) or string. Normalise to bonafide/spoof."""
    if isinstance(raw, str):
        s = raw.lower().replace("-", "")
        if "bona" in s or s == "real" or s == "genuine":
            return "bonafide"
        if "spoof" in s or "fake" in s:
            return "spoof"
    if isinstance(raw, (int, bool)):
        # Convention varies — assume 0 = bonafide, 1 = spoof. Adjust if wrong.
        return "spoof" if int(raw) == 1 else "bonafide"
    return str(raw)


def main() -> None:
    parquets = sorted(PARQUET_DIR.glob("test-*.parquet"))
    if not parquets:
        print(f"ERROR: no test-*.parquet found in {PARQUET_DIR}", file=sys.stderr)
        sys.exit(1)

    FLAC_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for pq in parquets:
        print(f"Reading {pq.name}...")
        df = pd.read_parquet(pq)
        for r in df.itertuples(index=False):
            name = r.audio_name
            audio = r.audio
            audio_bytes = audio["bytes"] if isinstance(audio, dict) else audio
            (FLAC_DIR / name).write_bytes(audio_bytes)
            rows.append({
                "file": name,
                "label": _normalise_label(r.label),
                "method": _extract_method(name),
            })

    meta = pd.DataFrame(rows)
    meta.to_csv(META_CSV, index=False)
    print(f"\nExtracted {len(rows)} clips to {FLAC_DIR}")
    print(f"Wrote {META_CSV}")
    print("\nLabel counts:")
    print(meta["label"].value_counts())
    print("\nMethod counts:")
    print(meta["method"].value_counts())


if __name__ == "__main__":
    main()
