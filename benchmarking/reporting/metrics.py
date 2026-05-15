"""
Metric computation for anti-spoofing benchmarks.

All functions are pure (no I/O), model-agnostic, and dataset-agnostic.
EER delegates to eval_metrics.compute_eer (official ASVspoof DET-curve method).
Dataset-specific metrics (e.g. min-tDCF) are handled by DatasetAdapter.extra_metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..base.dataset_base import Trial
from ..config import CHUNK_DURATION_MS
from .eval_metrics import compute_eer

# ------------------- DETECTION METRICS --------------------
def compute_detection_metrics(
    all_scores: dict[str, float],
    trials: list[Trial],
    positive_class: str = "bonafide",
) -> dict:
    """
    Compute EER, AUC-ROC, FAR/FRR, classification metrics,
    and per-condition EER.

    `trials` is dataset-agnostic — any DatasetAdapter.load_trials() output works.
    Dataset-specific metrics (min-tDCF) are merged in by __main__ via extra_metrics().

    positive_class: "bonafide" (auth framing — model returns bonafide score, high=positive)
                    or "spoof" (security framing — high score still means bonafide,
                    so predictions are inverted: low score = predicted spoof = positive).
                    Only affects precision/recall/F1/FAR/FRR. EER, AUC, accuracy,
                    min-tDCF are convention-invariant.
    """
    if positive_class not in ("bonafide", "spoof"):
        raise ValueError(f"positive_class must be 'bonafide' or 'spoof', got {positive_class!r}")

    utt_to_label = {t.utt_id: t.label for t in trials}
    utt_to_condition = {t.utt_id: t.condition for t in trials}

    scored_ids = list(all_scores.keys())
    scores_arr = np.array([all_scores[u] for u in scored_ids])
    labels_arr = np.array([utt_to_label[u] for u in scored_ids])

    bona_scores = scores_arr[labels_arr == "bonafide"]
    spoof_scores = scores_arr[labels_arr == "spoof"]

    eer, eer_threshold = compute_eer(bona_scores, spoof_scores)

    # Model always returns bonafide score (per BenchmarkModel contract).
    # If user picks spoof as positive, invert the prediction direction and the
    # AUC score axis so sklearn interprets "high = positive" correctly.
    if positive_class == "bonafide":
        binary_labels = (labels_arr == "bonafide").astype(int)
        preds = (scores_arr >= eer_threshold).astype(int)
        auc_scores = scores_arr
    else:
        binary_labels = (labels_arr == "spoof").astype(int)
        preds = (scores_arr < eer_threshold).astype(int)
        auc_scores = -scores_arr

    results = {
        "eer_pct": 100 * eer,
        "eer_threshold": eer_threshold,
        "positive_class": positive_class,
        "auc_roc": roc_auc_score(binary_labels, auc_scores),
        "far": float(
            np.sum((preds == 1) & (binary_labels == 0))
            / max(np.sum(binary_labels == 0), 1)
        ),
        "frr": float(
            np.sum((preds == 0) & (binary_labels == 1))
            / max(np.sum(binary_labels == 1), 1)
        ),
        "accuracy": accuracy_score(binary_labels, preds),
        "precision": precision_score(binary_labels, preds, zero_division=0),
        "recall": recall_score(binary_labels, preds, zero_division=0),
        "f1": f1_score(binary_labels, preds, zero_division=0),
    }

    conditions_arr = np.array([utt_to_condition[u] for u in scored_ids])
    condition_eers = {}
    for cond in sorted(set(conditions_arr)):
        mask = conditions_arr == cond
        c_bona = scores_arr[mask & (labels_arr == "bonafide")]
        c_spoof = scores_arr[mask & (labels_arr == "spoof")]
        if len(c_bona) > 0 and len(c_spoof) > 0:
            c_eer, _ = compute_eer(c_bona, c_spoof)
            condition_eers[cond] = 100 * c_eer
    results["condition_eers"] = condition_eers

    return results


# ----------------- RTF / LATENCY METRICS ------------------
def compute_rtf_stats(rtf_values: list[float], chunk_ms: int = CHUNK_DURATION_MS) -> dict:
    arr = np.array(rtf_values)
    chunk_duration_s = chunk_ms / 1000.0
    return {
        "rtf_mean": float(arr.mean()),
        "rtf_median": float(np.median(arr)),
        "rtf_p95": float(np.percentile(arr, 95)),
        "rtf_max": float(arr.max()),
        "latency_mean_ms": float(arr.mean() * chunk_duration_s * 1000),
        "latency_median_ms": float(np.median(arr) * chunk_duration_s * 1000),
        "latency_p95_ms": float(np.percentile(arr, 95) * chunk_duration_s * 1000),
    }
