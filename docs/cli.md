# CLI Reference

The benchmark is invoked as a Python module:

```bash
python -m benchmarking --model <model> --dataset <dataset> [options]
```

Entry point: `benchmarking/__main__.py` -> `benchmarking/cli.py::build_parser` -> `benchmarking/runner.py::run`.

---

## Required Arguments

### `--model {filterpass-sap-v5, wav2vec2-aasist, nes2net, tcm, xlsr-mamba}`

Model adapter to evaluate. Resolves against `benchmarking.models.REGISTRY`.

### `--dataset {asvspoof2019-la, asvspoof2021-la, asvspoof2021-df, in-the-wild, dfadd, codecfake-a1}`

Dataset adapter. Resolves against `benchmarking.datasets.REGISTRY`.

---

## Dataset Path Overrides

Each dataset adapter ships a `DEFAULT_EVAL_DIR` / `DEFAULT_KEYS_DIR`. Override only when your local layout differs.

| Flag         | Default              | Purpose                                  |
| ------------ | -------------------- | ---------------------------------------- |
| `--eval_dir` | adapter default      | Override audio root                      |
| `--keys_dir` | adapter default      | Override keys / metadata / protocol root |

---

## Output

| Flag        | Default                                  | Notes                                                |
| ----------- | ---------------------------------------- | ---------------------------------------------------- |
| `--out_dir` | `results/<model>-<dataset>[-positive]`   | `-positive` suffix added when `--positive_class spoof` |

Writes `scores.txt`, `skipped.txt`, `summary.txt` to `out_dir`, and appends one row to `metrics_summary.csv` at repo root.

---

## Inference

| Flag             | Default | Description                                                                        |
| ---------------- | ------- | ---------------------------------------------------------------------------------- |
| `--batch_size`   | 32      | Inference batch size                                                               |
| `--num_workers`  | 4       | DataLoader workers                                                                 |
| `--chunk_ms`     | 1000    | Chunk duration. Allowed: `500, 1000, 2000, 3000, 4000`                             |
| `--static`       | off     | Full-utterance mode. One forward pass per file. Overrides `--chunk_ms`             |
| `--weights_path` | none    | Path to fine-tuned checkpoint (`.pth`/`.pt`). Required for SOTA model adapters     |

In chunked mode, per-utterance score is mean of chunk scores. In static mode, audio is fed whole (model-internal length handling).

---

## VAD + Sliding Window

| Flag         | Default | Description                                                                 |
| ------------ | ------- | --------------------------------------------------------------------------- |
| `--use_vad`  | off     | Apply WebRTC VAD, only chunk voiced segments                                |
| `--vad_mode` | 2       | VAD aggressiveness `0-3` (3 = strictest)                                    |
| `--overlap`  | 0       | Sliding window overlap percent `0-99` (e.g. `50` = 50% hop)                 |

---

## Metric Framing

### `--positive_class {bonafide, spoof}`

Which class counts as positive for precision / recall / F1 / FAR / FRR.

- `bonafide` (default): authentication framing. "Did the system correctly admit a real speaker?"
- `spoof`: security framing. "Did the system correctly catch a spoof?"

EER, AUC-ROC, accuracy, and min-tDCF are framing-invariant. When `spoof` is selected, the output dir gets a `-positive` suffix to keep both runs side-by-side without overwriting.

---

## Examples

```bash
# Default run
python -m benchmarking --model filterpass-sap-v5 --dataset asvspoof2019-la

# SOTA model with weights
python -m benchmarking --model nes2net --dataset asvspoof2021-la \
    --weights_path model_weights/nes2netx/nes2netx.pth

# Security framing (spoof as positive class)
python -m benchmarking --model filterpass-sap-v5 --dataset in-the-wild \
    --positive_class spoof

# Static (full-utterance) inference
python -m benchmarking --model filterpass-sap-v5 --dataset asvspoof2019-la --static

# VAD + 50% overlap sliding window
python -m benchmarking --model filterpass-sap-v5 --dataset in-the-wild \
    --use_vad --vad_mode 3 --overlap 50

# Override dataset paths
python -m benchmarking --model tcm --dataset asvspoof2021-df \
    --eval_dir /data/asv21/df/flac --keys_dir /data/asv21/df/keys \
    --weights_path model_weights/tcm/tcm.pth
```

---

## Batch Runner

`scripts/run_all_benchmarks.py` sequences the model x dataset matrix and shells out to `python -m benchmarking` per cell.

| Flag               | Default               | Description                                |
| ------------------ | --------------------- | ------------------------------------------ |
| `--models`         | matrix in script      | Subset to run                              |
| `--datasets`       | matrix in script      | Subset to run                              |
| `--skip_existing`  | off                   | Skip cells whose `out_dir` already exists  |
| `--dry_run`        | off                   | Print commands without executing           |
| `--log_dir`        | `results/_logs`       | Per-run stdout/stderr capture              |

Weights paths for SOTA models are hard-coded in the script's `WEIGHTS` dict - edit there. Failures don't stop the queue; final summary lists exit codes.

---

## Exit Codes

- `0` - success
- `1` - no scores produced (bad paths or all loads failed), or one or more cells failed in batch runner

A trial-accounting check (`scored + skipped == loaded`) prints a `WARNING` line if numbers don't match, but doesn't fail the run.

---

## Adding a New Model or Dataset

See [`benchmarking_pipeline.md`](benchmarking_pipeline.md). One-line summary:

1. Subclass `BenchmarkModel` or `DatasetAdapter` in `benchmarking/models/` or `benchmarking/datasets/`.
2. Register the class in the corresponding `__init__.py` `REGISTRY` dict.

The CLI choices update automatically from the registry keys.
