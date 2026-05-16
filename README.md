# filterpass-benchmark

Model-agnostic, dataset-agnostic deepfake audio detection benchmark. Evaluates anti-spoofing models (Filterpass-SAP v5, Wav2Vec2-AASIST, Nes2Net, TCM, XLSR-Mamba) against ASVspoof 2019/2021, In-the-Wild, DFADD, and CodecFake.

## Quickstart

```bash
pip install -r requirements.txt
# install torch wheel for your CUDA build from pytorch.org first

python -m benchmarking --model filterpass-sap-v5 --dataset asvspoof2019-la
```

Results land in `results/<model>-<dataset>/` and append to `metrics_summary.csv` at repo root.

## Repository Layout

```
benchmarking/        # CLI + runner + model/dataset adapters
  cli.py             # argparse definition
  runner.py          # orchestrates load -> infer -> metrics -> report
  models/            # one file per model adapter (registry in __init__.py)
  datasets/          # one file per dataset adapter (registry in __init__.py)
  pipeline/          # audio loader, chunking, VAD, inference loop
  reporting/         # metrics + per-run summary + CSV append
data/                # datasets (gitignored)
model_weights/       # checkpoints (gitignored)
results/             # per-run outputs (gitignored)
scripts/             # dataset download/extract + batch run script
notebooks/           # analysis notebook for metrics_summary.csv
docs/                # pipeline architecture, CLI reference, experiments
pdf/                 # draft report PDFs
metrics_summary.csv  # appended one row per run
```

## Models

| Key                  | Description                                  | Needs `--weights_path` |
| -------------------- | -------------------------------------------- | ---------------------- |
| `filterpass-sap-v5`  | Wav2Vec2-base + Self-Attention Pooling (ours)| no (HF download)       |
| `wav2vec2-aasist`    | Wav2Vec2 XLS-R + AASIST                      | yes                    |
| `nes2net`            | Nes2Net SOTA                                 | yes                    |
| `tcm`                | TCM SOTA                                     | yes                    |
| `xlsr-mamba`         | XLSR + Mamba                                 | yes                    |

## Datasets

| Key                | Source                                  |
| ------------------ | --------------------------------------- |
| `asvspoof2019-la`  | ASVspoof 2019 LA eval                   |
| `asvspoof2021-la`  | ASVspoof 2021 LA eval                   |
| `asvspoof2021-df`  | ASVspoof 2021 DF eval (codec-transcoded)|
| `in-the-wild`      | Müller et al. 2022                      |
| `dfadd`            | DFADD (Du et al. 2024)                  |
| `codecfake-a1`     | CodecFake A1 (codec re-synthesis)       |

## Data Acquisition

```bash
python scripts/download_asvspoof2019_la.py    # Kaggle (needs kaggle.json)
python scripts/download_codecfake.py --subset A1
python scripts/extract_dfadd.py
```

ASVspoof 2021 LA/DF and In-the-Wild are downloaded manually from their official Zenodo records.

## Batch Runs

```bash
python scripts/run_all_benchmarks.py                          # full matrix
python scripts/run_all_benchmarks.py --skip_existing          # resume
python scripts/run_all_benchmarks.py --models filterpass-sap-v5 --datasets dfadd
python scripts/run_all_benchmarks.py --dry_run
```

Each run logs to `results/_logs/<model>__<dataset>.log` and continues on failure.

## Outputs

Per run (`results/<model>-<dataset>/`):
- `scores.txt` - one line per utterance: `utt_id score label`
- `skipped.txt` - utterances that failed to load
- `summary.txt` - full metrics block

Global: `metrics_summary.csv` - one row per run with EER, min-tDCF, AUC, accuracy, F1, precision, recall, RTF, latency, VRAM.

## Documentation

- [`docs/cli.md`](docs/cli.md) - full CLI reference
- [`docs/benchmarking_pipeline.md`](docs/benchmarking_pipeline.md) - architecture and adapter contracts
- [`docs/experiments.md`](docs/experiments.md) - benchmark results write-up

## Requirements

- Python >= 3.10
- ffmpeg on PATH (fallback decoder for codec-transcoded FLAC)
- CUDA toolkit + driver for GPU (CPU fallback works)
