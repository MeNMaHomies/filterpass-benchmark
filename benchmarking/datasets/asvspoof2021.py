"""
ASVspoof 2021 dataset adapters (LA and DF tasks).

Both tasks share the same CM trial_metadata.txt format — a space-separated
file with no header. Column indices for `condition` differ between tasks:
LA uses the trim/codec column (6), DF uses the codec column (2). Phase,
label, and utt_id columns match.

LA has ASV scores enabling min-tDCF; DF does not.

Expected layout under `keys_dir`:
    CM/trial_metadata.txt                              (both)
    ASV/trial_metadata.txt                             (LA only)
    ASV/ASVTorch_Kaldi/score.txt                       (LA only, optional)
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from ..base.dataset_base import DatasetAdapter, Trial
from ..reporting import eval_metrics as em

_CM_KEY = os.path.join("CM", "trial_metadata.txt")
_ASV_KEY = os.path.join("ASV", "trial_metadata.txt")
_ASV_SCR = os.path.join("ASV", "ASVTorch_Kaldi", "score.txt")
_COL_ASV_SCORE = 2


class ASVspoof2021Base(DatasetAdapter):
    """Shared logic for ASVspoof 2021 LA and DF tasks."""

    NAME: str = "ASVspoof 2021"
    DEFAULT_EVAL_DIR: str = ""
    DEFAULT_KEYS_DIR: str = ""

    COL_UTT: int = 1
    COL_LABEL: int = 5
    COL_CONDITION: int = 6
    COL_PHASE: int = 7

    HAS_ASV: bool = False

    def __init__(self, eval_dir: str | None = None, keys_dir: str | None = None):
        self._eval_dir = eval_dir or self.DEFAULT_EVAL_DIR
        self._keys_dir = keys_dir or self.DEFAULT_KEYS_DIR

    @classmethod
    def from_cli(cls, args):
        from ..paths import abs_path  # noqa: PLC0415

        return cls(
            eval_dir=abs_path(args.eval_dir) if args.eval_dir else abs_path(cls.DEFAULT_EVAL_DIR),
            keys_dir=abs_path(args.keys_dir) if args.keys_dir else abs_path(cls.DEFAULT_KEYS_DIR),
        )

    @property
    def name(self) -> str:
        return self.NAME

    def load_trials(self, phase: str) -> list[Trial]:
        cm_file = os.path.join(self._keys_dir, _CM_KEY)
        if not os.path.exists(cm_file):
            print(f"ERROR: CM keys not found: {cm_file}")
            sys.exit(1)

        meta = pd.read_csv(cm_file, sep=" ", header=None)
        phase_rows = meta if phase is None else meta[meta[self.COL_PHASE] == phase]

        if phase is not None and len(phase_rows) == 0:
            print(f"WARNING: No entries for phase='{phase}'. Using all entries.")
            phase_rows = meta

        label = phase if phase is not None else "all"
        print(f"CM trials loaded ({label}): {len(phase_rows)}")

        trials = [
            Trial(
                utt_id=str(row[self.COL_UTT]),
                label=str(row[self.COL_LABEL]),
                condition=str(row[self.COL_CONDITION]),
            )
            for _, row in phase_rows.iterrows()
        ]

        # Filter to files actually present on disk — supports partial downloads
        # (e.g. ASVspoof2021 DF eval ships as 4 tar parts).
        if os.path.isdir(self._eval_dir):
            present = {
                os.path.splitext(fn)[0]
                for fn in os.listdir(self._eval_dir)
                if fn.endswith(".flac")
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
        return os.path.join(self._eval_dir, utt_id + ".flac")

    def extra_metrics(
        self,
        scores: dict[str, float],
        trials: list[Trial],
        phase: str,
    ) -> dict:
        if not self.HAS_ASV:
            return {}

        asv_key_file = os.path.join(self._keys_dir, _ASV_KEY)
        asv_scr_file = os.path.join(self._keys_dir, _ASV_SCR)

        if not os.path.exists(asv_key_file) or not os.path.exists(asv_scr_file):
            print("WARNING: ASV keys/scores not found — skipping min-tDCF.")
            return {"min_tDCF": None}

        asv_key = pd.read_csv(asv_key_file, sep=" ", header=None)
        asv_scr = pd.read_csv(asv_scr_file, sep=" ", header=None)

        phase_mask = slice(None) if phase is None else asv_key[self.COL_PHASE] == phase
        asv_scr_phase = asv_scr[phase_mask]

        tar_asv = asv_scr_phase[_COL_ASV_SCORE][
            asv_key[phase_mask][self.COL_LABEL] == "target"
        ].values
        non_asv = asv_scr_phase[_COL_ASV_SCORE][
            asv_key[phase_mask][self.COL_LABEL] == "nontarget"
        ].values
        spoof_asv = asv_scr_phase[_COL_ASV_SCORE][
            asv_key[phase_mask][self.COL_LABEL] == "spoof"
        ].values

        _, asv_threshold = em.compute_eer(tar_asv, non_asv)
        Pfa_asv, Pmiss_asv, _, Pfa_spoof_asv = em.obtain_asv_error_rates(
            tar_asv, non_asv, spoof_asv, asv_threshold
        )

        utt_to_label = {t.utt_id: t.label for t in trials}
        scored_ids = list(scores.keys())
        scores_arr = np.array([scores[u] for u in scored_ids])
        labels_arr = np.array([utt_to_label[u] for u in scored_ids])

        bona_scores = scores_arr[labels_arr == "bonafide"]
        spoof_scores = scores_arr[labels_arr == "spoof"]

        Pspoof = 0.05
        cost_model = {
            "Pspoof": Pspoof,
            "Ptar": (1 - Pspoof) * 0.99,
            "Pnon": (1 - Pspoof) * 0.01,
            "Cmiss": 1,
            "Cfa": 10,
            "Cfa_spoof": 10,
        }
        tDCF_curve, _ = em.compute_tDCF(
            bona_scores, spoof_scores,
            Pfa_asv, Pmiss_asv, Pfa_spoof_asv,
            cost_model, False,
        )
        return {"min_tDCF": float(np.min(tDCF_curve))}


class ASVspoof2021LA(ASVspoof2021Base):
    NAME = "ASVspoof 2021 LA"
    DEFAULT_EVAL_DIR = "data/ASVSpoof2021_LA/ASVspoof2021_LA_eval/flac"
    DEFAULT_KEYS_DIR = "data/ASVSpoof2021_LA/keys/LA"

    COL_CONDITION = 6   # trim/codec marker
    HAS_ASV = True


class ASVspoof2021DF(ASVspoof2021Base):
    NAME = "ASVspoof 2021 DF"
    DEFAULT_EVAL_DIR = "data/ASVSpoof2021_DF/ASVspoof2021_DF_eval/flac"
    DEFAULT_KEYS_DIR = "data/ASVSpoof2021_DF/keys/DF"

    COL_CONDITION = 2   # codec (nocodec, low_m4a, mp3m4a, ...)
    HAS_ASV = False
