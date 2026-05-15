"""
In-the-Wild dataset adapter (Müller et al. 2022).

HuggingFace: https://huggingface.co/datasets/mueller91/In-The-Wild

Expected layout under `eval_dir`:
    <eval_dir>/*.wav
    <eval_dir>/meta.csv          # columns: file,speaker,label

meta.csv label values are "bona-fide" and "spoof"; the adapter normalises
"bona-fide" to "bonafide" so the metrics layer's label comparisons work
without changes.

There is only one partition — `phase` is ignored.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

from ..base.dataset_base import DatasetAdapter, Trial


class InTheWild(DatasetAdapter):
    DEFAULT_EVAL_DIR = "data/InTheWild/release_in_the_wild"
    DEFAULT_KEYS_DIR = "data/InTheWild/release_in_the_wild/meta.csv"

    NAME = "In-the-Wild"

    def __init__(self, eval_dir: str | None = None, keys_dir: str | None = None):
        self._eval_dir = eval_dir or self.DEFAULT_EVAL_DIR
        self._meta_csv = keys_dir or self.DEFAULT_KEYS_DIR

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
            sys.exit(1)

        meta = pd.read_csv(self._meta_csv)
        print(f"In-the-Wild trials loaded: {len(meta)}")

        trials = [
            Trial(
                utt_id=os.path.splitext(str(row.file))[0],
                label="bonafide" if row.label == "bona-fide" else str(row.label),
                condition=str(row.speaker),
            )
            for row in meta.itertuples(index=False)
        ]

        # Filter to files present on disk — supports partial downloads.
        if os.path.isdir(self._eval_dir):
            present = {
                os.path.splitext(fn)[0]
                for fn in os.listdir(self._eval_dir)
                if fn.endswith(".wav")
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
        return os.path.join(self._eval_dir, utt_id + ".wav")
