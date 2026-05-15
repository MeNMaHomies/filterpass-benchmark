"""Benchmark execution: build model + dataset, run inference, write reports."""

from __future__ import annotations

import argparse
import os
import sys

import torch

from .config import BenchmarkConfig
from .datasets import REGISTRY as DATASET_REGISTRY
from .models import REGISTRY as MODEL_REGISTRY
from .paths import abs_path
from .pipeline import build_loader, run_inference
from .reporting import reporter
from .reporting.metrics import compute_detection_metrics, compute_rtf_stats


def run(args: argparse.Namespace) -> None:
    default_name = f"results/{args.model}-{args.dataset}"
    if args.positive_class == "spoof":
        default_name += "-positive"
    out_dir = abs_path(args.out_dir or default_name)

    cfg = BenchmarkConfig(
        out_dir=out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        static=args.static,
        chunk_ms=args.chunk_ms,
        vad=args.use_vad,
        vad_mode=args.vad_mode,
        overlap_pct=args.overlap,
    )

    # ------------------------- MODEL --------------------------
    model = MODEL_REGISTRY[args.model].from_cli(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.load(device)
    param_count = model.parameter_count()
    vram_load_gb = _peak_vram(device)
    print(f"Parameters: {param_count:,}")

    # ------------------------ DATASET -------------------------
    dataset = DATASET_REGISTRY[args.dataset].from_cli(args)
    trials = dataset.load_trials(cfg.phase)

    # ----------------------- INFERENCE ------------------------
    os.makedirs(out_dir, exist_ok=True)

    flac_paths = [dataset.audio_path(t.utt_id) for t in trials]
    print(
        f"\nRunning inference on {len(flac_paths)} utterances "
        f"({cfg.num_workers} loader workers, batch_size={cfg.batch_size})..."
    )
    if cfg.static:
        print("Mode: static (full utterance, no chunking)")
    else:
        print(f"Mode: chunked ({cfg.chunk_ms}ms, {cfg.chunk_samples} samples per chunk)")
    if cfg.vad:
        print(f"VAD enabled (mode={cfg.vad_mode}, overlap={cfg.overlap_pct}%)")

    loader = build_loader(
        flac_paths,
        cfg.num_workers,
        use_vad=cfg.vad,
        vad_mode=cfg.vad_mode,
        overlap_pct=cfg.overlap_pct,
        chunk_samples=cfg.chunk_samples,
        normalize=model.normalize_input,
        static=cfg.static,
    )
    all_scores, all_rtf, skipped_ids = run_inference(
        model, loader, device, cfg.batch_size, cfg.chunk_ms, cfg.static
    )
    vram_peak_gb = _peak_vram(device)

    if not all_scores:
        print("No scores produced. Check --eval_dir and --keys_dir paths.")
        sys.exit(1)

    # Sanity check: every loaded trial must be either scored or skipped.
    # Catches silent drops between load_trials and inference (e.g. loader
    # dedup, off-by-one, registry mismatch).
    accounted = len(all_scores) + len(skipped_ids)
    if accounted != len(trials):
        print(
            f"WARNING: trial accounting mismatch — "
            f"{len(trials)} loaded, {len(all_scores)} scored, "
            f"{len(skipped_ids)} skipped, {len(trials) - accounted} missing"
        )
    else:
        print(
            f"Trial accounting OK: {len(all_scores)} scored + "
            f"{len(skipped_ids)} skipped = {len(trials)} loaded"
        )

    # ------------------------ METRICS -------------------------
    detection = compute_detection_metrics(all_scores, trials, positive_class=args.positive_class)
    detection.update(dataset.extra_metrics(all_scores, trials, cfg.phase))
    rtf_stats = compute_rtf_stats(all_rtf, cfg.chunk_ms)

    # ------------------------- REPORT -------------------------
    _emit_reports(
        out_dir, model.name, dataset.name, cfg,
        all_scores, skipped_ids, param_count, vram_load_gb, vram_peak_gb,
        detection, rtf_stats,
    )


def _peak_vram(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024**3)


def _emit_reports(
    out_dir, model_name, dataset_name, cfg,
    all_scores, skipped_ids, param_count, vram_load_gb, vram_peak_gb,
    detection, rtf_stats,
):
    reporter.print_results(
        detection, rtf_stats, len(all_scores), len(skipped_ids),
        param_count, vram_load_gb, vram_peak_gb, cfg.chunk_ms, cfg.static,
    )
    reporter.write_scores(out_dir, all_scores)
    reporter.write_skipped(out_dir, skipped_ids)
    reporter.write_summary(
        out_dir, model_name, dataset_name, cfg.phase,
        len(all_scores), len(skipped_ids), param_count, vram_load_gb, vram_peak_gb,
        detection, rtf_stats, cfg.chunk_ms, cfg.static,
    )

    csv_path = os.path.join(os.path.dirname(os.path.dirname(out_dir)), "metrics_summary.csv")
    reporter.append_to_csv(
        csv_path, model_name, dataset_name, cfg.phase,
        len(all_scores), len(skipped_ids), param_count, vram_load_gb, vram_peak_gb,
        detection, rtf_stats, cfg.chunk_ms, cfg.static,
    )

    print(f"\nResults saved to {out_dir}/")
    print("  scores.txt  — per-utterance scores")
    print("  skipped.txt — utterances that failed to load (if any)")
    print("  summary.txt — full metrics summary")
    print(f"  {csv_path} — appended to CSV")
