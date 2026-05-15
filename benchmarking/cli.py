"""CLI argument definition for the benchmark."""

from __future__ import annotations

import argparse

from .config import CHUNK_DURATION_MS
from .datasets import REGISTRY as DATASET_REGISTRY
from .models import REGISTRY as MODEL_REGISTRY


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deepfake audio detection benchmark")

    p.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--dataset", required=True, choices=list(DATASET_REGISTRY.keys()))

    # Dataset path overrides (adapters supply defaults)
    p.add_argument(
        "--eval_dir",
        default=None,
        help="Override the dataset adapter's default eval audio directory",
    )
    p.add_argument(
        "--keys_dir",
        default=None,
        help="Override the dataset adapter's default keys/metadata directory",
    )

    p.add_argument(
        "--out_dir",
        default=None,
        help="Output directory (defaults to results/<model>-<dataset>)",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument(
        "--chunk_ms",
        type=int,
        default=CHUNK_DURATION_MS,
        choices=[500, 1000, 2000, 3000, 4000],
        help=f"Chunk duration in milliseconds (default: {CHUNK_DURATION_MS}ms)",
    )
    p.add_argument(
        "--static",
        action="store_true",
        help="Static mode: evaluate on full utterances with no chunking (overrides --chunk_ms)",
    )
    p.add_argument(
        "--positive_class",
        default="bonafide",
        choices=["bonafide", "spoof"],
        help=(
            "Which class is positive for precision/recall/F1/FAR/FRR. "
            "Default: bonafide (auth framing). Use 'spoof' for security framing. "
            "EER, AUC, accuracy, min-tDCF unaffected."
        ),
    )

    # ----------------- MODEL-SPECIFIC FLAGS -------------------
    p.add_argument(
        "--weights_path",
        default=None,
        help="Path to fine-tuned checkpoint (.pth / .pt)",
    )

    # --------------------- VAD / CHUNKING ---------------------
    p.add_argument(
        "--use_vad",
        action="store_true",
        help="Apply WebRTC VAD and run only on voiced segments",
    )
    p.add_argument(
        "--vad_mode",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="VAD aggressiveness (0=least, 3=most)",
    )
    p.add_argument(
        "--overlap",
        type=int,
        default=0,
        choices=range(0, 100),
        metavar="0-99",
        help="Sliding window overlap percentage",
    )

    return p
