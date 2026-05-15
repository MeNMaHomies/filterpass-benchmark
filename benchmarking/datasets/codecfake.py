"""
CodecFake dataset adapters (Xie et al. 2024).

Zenodo: https://zenodo.org/records/13838823 (A1-A3, C1-C6)
        https://zenodo.org/records/11125029 (C7 — multi-volume split)
        https://zenodo.org/records/13838106 (label.zip)

Layout after unzip:
    <eval_root>/<SUBSET>/<SUBSET>/*.wav         # audio
    <labels_root>/label/<SUBSET>.txt            # filename label condition (space-separated)

Label file rows: `<filename> <fake|real> <condition>`
Labels are normalised to bonafide/spoof; condition (codec/ALM id) is used
for the per-condition EER bucket.

Subsets:
    A1, A2, A3 — audio language model attacks (codec-LM)
    C1-C7      — bonafide + codec re-encoding variants (C7 = unseen codec)
"""

from __future__ import annotations

import os
import sys

from ..base.dataset_base import DatasetAdapter, Trial


class CodecFakeBase(DatasetAdapter):
    """Shared logic for CodecFake subsets."""

    SUBSET: str = ""
    NAME: str = "CodecFake"

    # Defaults assume the layout produced by scripts/download_codecfake.py.
    _DEFAULT_AUDIO_ROOT = "data/CodecFake"
    _DEFAULT_LABEL_ROOT = "data/CodecFake/label/label"

    def __init__(self, eval_dir: str | None = None, keys_dir: str | None = None):
        self._eval_dir = eval_dir or self._default_eval_dir()
        self._labels_path = keys_dir or self._default_labels_path()

    @classmethod
    def _default_eval_dir(cls) -> str:
        # Unzip produces nested <subset>/<subset>/ layout
        return os.path.join(cls._DEFAULT_AUDIO_ROOT, cls.SUBSET, cls.SUBSET)

    @classmethod
    def _default_labels_path(cls) -> str:
        return os.path.join(cls._DEFAULT_LABEL_ROOT, f"{cls.SUBSET}.txt")

    @classmethod
    def from_cli(cls, args):
        from ..paths import abs_path  # noqa: PLC0415

        return cls(
            eval_dir=(
                abs_path(args.eval_dir)
                if args.eval_dir
                else abs_path(cls._default_eval_dir())
            ),
            keys_dir=(
                abs_path(args.keys_dir)
                if args.keys_dir
                else abs_path(cls._default_labels_path())
            ),
        )

    @property
    def name(self) -> str:
        return self.NAME

    def load_trials(self, phase: str) -> list[Trial]:
        if not os.path.exists(self._labels_path):
            print(f"ERROR: label file not found: {self._labels_path}")
            sys.exit(1)

        trials: list[Trial] = []
        with open(self._labels_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                filename, raw_label, condition = parts[0], parts[1], parts[2]
                label = "bonafide" if raw_label == "real" else "spoof"
                trials.append(
                    Trial(
                        utt_id=os.path.splitext(filename)[0],
                        label=label,
                        condition=condition,
                    )
                )

        print(f"{self.NAME} trials loaded: {len(trials)}")

        # Filter to files present on disk — supports partial extraction.
        if os.path.isdir(self._eval_dir):
            present = {
                os.path.splitext(fn)[0]
                for fn in os.listdir(self._eval_dir)
                if fn.endswith((".wav", ".flac"))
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


class CodecFakeA1(CodecFakeBase):
    SUBSET = "A1"
    NAME = "CodecFake A1"
