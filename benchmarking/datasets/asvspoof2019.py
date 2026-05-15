"""
ASVspoof 2019 Logical Access (LA) dataset adapter.

Source: https://www.asvspoof.org/index2019.html
        Kaggle mirror: awsaf49/asvpoof-2019-dataset

Layout expected under `eval_dir` parent:
    <eval_dir>/*.flac                                # ASVspoof2019_LA_eval/flac
    <keys_dir>/ASVspoof2019.LA.cm.eval.trl.txt       # CM protocol
    <asv_dir>/ASVspoof2019.LA.asv.eval.gi.trl.txt    # ASV protocol  (optional)
    <asv_dir>/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt  # ASV scores  (optional)

CM protocol columns (space-separated, no header):
    0: speaker_id  1: utt_id  2: -  3: attack_id (A07-A19 or '-')  4: label
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from ..base.dataset_base import DatasetAdapter, Trial
from ..reporting import eval_metrics as em

_CM_KEY = "ASVspoof2019.LA.cm.eval.trl.txt"
_ASV_KEY = "ASVspoof2019.LA.asv.eval.gi.trl.txt"
_ASV_SCR = "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"

_COL_UTT = 1
_COL_CONDITION = 3   # attack_id (A07-A19 or '-' for bonafide)
_COL_LABEL = 4


class ASVspoof2019LA(DatasetAdapter):
    NAME = "ASVspoof 2019 LA"
    DEFAULT_EVAL_DIR = "data/ASVspoof2019_LA/LA/LA/ASVspoof2019_LA_eval/flac"
    DEFAULT_KEYS_DIR = "data/ASVspoof2019_LA/LA/LA/ASVspoof2019_LA_cm_protocols"
    DEFAULT_ASV_DIR = "data/ASVspoof2019_LA/LA/LA/ASVspoof2019_LA_asv_scores"

    def __init__(self, eval_dir: str | None = None, keys_dir: str | None = None):
        self._eval_dir = eval_dir or self.DEFAULT_EVAL_DIR
        self._keys_dir = keys_dir or self.DEFAULT_KEYS_DIR
        # ASV files live in a sibling dir; not exposed on CLI, just defaulted.
        self._asv_dir = self.DEFAULT_ASV_DIR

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
        cm_file = os.path.join(self._keys_dir, _CM_KEY)
        if not os.path.exists(cm_file):
            print(f"ERROR: CM keys not found: {cm_file}")
            sys.exit(1)

        meta = pd.read_csv(cm_file, sep=" ", header=None)
        print(f"CM trials loaded: {len(meta)}")

        trials = [
            Trial(
                utt_id=str(row[_COL_UTT]),
                label=str(row[_COL_LABEL]),
                condition=str(row[_COL_CONDITION]),
            )
            for _, row in meta.iterrows()
        ]

        # Filter to files present on disk — supports partial downloads.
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
        asv_scr_file = os.path.join(self._asv_dir, _ASV_SCR)
        if not os.path.exists(asv_scr_file):
            print("WARNING: ASV scores not found — skipping min-tDCF.")
            return {"min_tDCF": None}

        # 2019 ASV scores: `label asv_label score` (3 cols, space-separated).
        asv = pd.read_csv(asv_scr_file, sep=" ", header=None,
                          names=["label", "asv_label", "score"])

        tar_asv = asv.loc[asv["asv_label"] == "target", "score"].to_numpy()
        non_asv = asv.loc[asv["asv_label"] == "nontarget", "score"].to_numpy()
        spoof_asv = asv.loc[asv["asv_label"] == "spoof", "score"].to_numpy()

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
