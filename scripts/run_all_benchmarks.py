"""
Sequentially run benchmark across a configured matrix of models × datasets.

Each run shells out to `python -m benchmarking ...` and writes its own
results dir + appends to metrics_summary.csv. Failures don't stop the
queue — they're logged and the script continues.

Configure the matrix in the MODELS / DATASETS / POSITIVE_CLASSES lists
below, or override on the CLI:

    python scripts/run_all_benchmarks.py
    python scripts/run_all_benchmarks.py --positive_classes spoof
    python scripts/run_all_benchmarks.py --models filterpass-sap-v5 tcm
    python scripts/run_all_benchmarks.py --datasets asvspoof2019-la dfadd
    python scripts/run_all_benchmarks.py --dry_run
    python scripts/run_all_benchmarks.py --skip_existing   # skip runs whose out_dir already exists
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# Matrix defaults — edit to taste.
MODELS = [
    "nes2net",
    "tcm",
]
DATASETS = [
    "asvspoof2019-la",
    "asvspoof2021-la",
    "asvspoof2021-df",
    "in-the-wild",
    "dfadd",
    "codecfake-a1",
]
# Models requiring --weights_path. Map model -> local checkpoint path.
# Edit these to point at your actual weight files (under model_weights/).
WEIGHTS = {
    "wav2vec2-aasist": "model_weights/wav2vec2-aasist/LA_model.pth",
    "nes2net": "model_weights/nes2netx/nes2netx.pth",
    "tcm": "model_weights/tcm/tcm.pth",
}


def _out_dir(model: str, dataset: str) -> Path:
    return Path(f"results/{model}-{dataset}")


def _build_cmd(model: str, dataset: str) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "benchmarking",
        "--model",
        model,
        "--dataset",
        dataset,
    ]
    if model in WEIGHTS:
        cmd.extend(["--weights_path", WEIGHTS[model]])
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(description="Run benchmark matrix sequentially")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--dry_run", action="store_true", help="Print commands, don't run")
    p.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip runs whose results dir already exists",
    )
    p.add_argument(
        "--log_dir",
        default="results/_logs",
        help="Directory for per-run stdout/stderr capture",
    )
    args = p.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(m, d) for m in args.models for d in args.datasets]
    total = len(jobs)

    failures: list[tuple[str, str, int]] = []
    skipped: list[tuple[str, str]] = []

    print(
        f"Queued {total} runs: {len(args.models)} models × "
        f"{len(args.datasets)} datasets\n"
    )

    for i, (model, dataset) in enumerate(jobs, 1):
        out = _out_dir(model, dataset)
        cmd = _build_cmd(model, dataset)
        tag = f"[{i}/{total}] {model} | {dataset}"

        if args.skip_existing and out.exists():
            print(f"{tag} -> SKIP (out_dir exists: {out})")
            skipped.append((model, dataset))
            continue

        print(f"\n{tag}")
        print(f"  cmd: {' '.join(cmd)}")
        print(f"  out: {out}")

        if args.dry_run:
            continue

        log_path = log_dir / f"{model}__{dataset}.log"
        t0 = time.perf_counter()
        # Tee child output to both terminal (live progress bars) and log file.
        with log_path.open("w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
            returncode = proc.wait()
        elapsed = time.perf_counter() - t0

        if returncode == 0:
            print(f"  OK in {elapsed:.1f}s (log: {log_path})")
        else:
            print(f"  FAILED exit={returncode} after {elapsed:.1f}s (log: {log_path})")
            failures.append((model, dataset, returncode))

    print("\n" + "=" * 60)
    print(f"Completed: {total - len(failures) - len(skipped)} / {total}")
    if skipped:
        print(f"Skipped:   {len(skipped)}")
        for m, d in skipped:
            print(f"  - {m} | {d}")
    if failures:
        print(f"Failures:  {len(failures)}")
        for m, d, rc in failures:
            print(f"  - {m} | {d} (exit {rc})")
        sys.exit(1)


if __name__ == "__main__":
    main()
