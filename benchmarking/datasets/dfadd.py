"""
DFADD dataset adapter (Du et al. 2024).

HuggingFace: https://huggingface.co/datasets/isjwdu/DFADD

Pipeline expects pre-extracted FLAC files + meta.csv, produced by
`scripts/extract_dfadd.py` (one-time, unpacks the test parquet shards).

Expected layout under `eval_dir` parent:
    <eval_dir>/<utt_id>.flac
    <keys_dir>           # path to test_meta.csv

meta.csv columns: file, label, method

label is already normalised to "bonafide"/"spoof" by the extraction script.
`method` is used as the per-condition EER bucket so per-attack performance
falls out of the standard report.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

from ..base.dataset_base import DatasetAdapter, Trial


class DFADD(DatasetAdapter):
    DEFAULT_EVAL_DIR = "data/DFADD/test_flac"
    DEFAULT_KEYS_DIR = "data/DFADD/test_meta.csv"

    NAME = "DFADD"

    def __init__(self, eval_dir: str | None = None, keys_dir: str | None = None):
        self._eval_dir = eval_dir or self.DEFAULT_EVAL_DIR
        self._meta_csv = keys_dir or self.DEFAULT_KEYS_DIR
        # utt_id (stem) -> full filename with original extension.
        # Bonafide samples are .wav, spoof samples are .flac in this dataset.
        self._file_by_id: dict[str, str] = {}

    @classmethod
    def from_cli(cls, args):
        from ..paths import abs_path  # noqa: PLC0415

        return cls(
            eval_dir=(
                abs_path(args.eval_dir)
                if args.eval_dir
                else abs_path(cls.DEFAULT_EVAL_DIR)
            ),
            keys_dir=(
                abs_path(args.keys_dir)
                if args.keys_dir
                else abs_path(cls.DEFAULT_KEYS_DIR)
            ),
        )

    @property
    def name(self) -> str:
        return self.NAME

    def load_trials(self, phase: str) -> list[Trial]:
        if not os.path.exists(self._meta_csv):
            print(f"ERROR: meta.csv not found: {self._meta_csv}")
            print("Run scripts/extract_dfadd.py first.")
            sys.exit(1)

        meta = pd.read_csv(self._meta_csv)
        print(f"DFADD trials loaded: {len(meta)}")

        # Build utt_id -> filename map from meta (preserves original extension).
        self._file_by_id = {
            os.path.splitext(str(row.file))[0]: str(row.file)
            for row in meta.itertuples(index=False)
        }

        trials = [
            Trial(
                utt_id=os.path.splitext(str(row.file))[0],
                label=str(row.label),
                condition=str(row.method),
            )
            for row in meta.itertuples(index=False)
        ]

        # Filter to files present on disk — supports partial extraction.
        # Accepts .flac (spoof) or .wav (bonafide); index by stem.
        if os.path.isdir(self._eval_dir):
            present = {
                os.path.splitext(fn)[0]
                for fn in os.listdir(self._eval_dir)
                if fn.endswith((".flac", ".wav"))
            }
            before = len(trials)
            trials = [t for t in trials if t.utt_id in present]
            if len(trials) < before:
                print(
                    f"Filtered to files present on disk: "
                    f"{len(trials)}/{before} trials retained"
                )

        return trials

    def audio_path(self, utt_id: str) -> str:
        filename = self._file_by_id.get(utt_id, utt_id + ".flac")
        return os.path.join(self._eval_dir, filename)
