<p align="center">
  <img src="docs/images/banner.webp" width="860" alt="FilterPass Benchmark">
</p>

<h3 align="center">How well can a small model hear a fake?</h3>

<p align="center">One test bench for deepfake voice detectors, on six public datasets.</p>

<p align="center">
  <img src="https://img.shields.io/badge/models-5-ef4444?style=flat-square" alt="5 models"> 
  <img src="https://img.shields.io/badge/datasets-6-3f8ef0?style=flat-square" alt="6 datasets"> 
  <img src="https://img.shields.io/badge/made%20with-Python%203.10%2B-2a8f4f?style=flat-square" alt="Made with Python 3.10 or newer">
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;&bull;&nbsp;
  <a href="#models">Models</a> &nbsp;&bull;&nbsp;
  <a href="#datasets">Datasets</a> &nbsp;&bull;&nbsp;
  <a href="#outputs">Outputs</a> &nbsp;&bull;&nbsp;
  <a href="https://github.com/MeNMaHomies/filterpass-mobile">The app</a>
</p>

<p align="center">
  <img src="docs/images/accuracy.webp" width="760" alt="Accuracy of four models on six datasets">
</p>

<p align="center"><sub>Accuracy for each model and dataset, from the <a href="notebooks/benchmark_analysis.ipynb">analysis notebook</a>. Higher is better.</sub></p>

It runs any supported model on any supported dataset and writes the same scores for each, so they can be compared fairly.

<table>
  <tr>
    <td width="50%"><img src="docs/images/cost.webp" alt="Bars of latency, memory and size"><br><p align="center">What each model costs to run</p></td>
    <td width="50%"><img src="docs/images/tradeoff.webp" alt="Error rate against latency"><br><p align="center">Small and fast, but more mistakes</p></td>
  </tr>
</table>

## Results

Averages over the six datasets, from the analysis notebook. EER is the equal error rate, where lower is better.

| Model | Accuracy | EER | Latency | Peak memory | Size |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FilterPass-SAP v5 (ours)** | 75.5% | 24.6% | 0.6 ms | 0.86 GB | 97 M |
| Wav2Vec2-AASIST | 90.2% | 9.8% | 2.6 ms | 2.37 GB | 318 M |
| TCM | 91.9% | 8.2% | 2.0 ms | 2.40 GB | 321 M |
| Nes2Net | 94.5% | 5.5% | 3.8 ms | 2.37 GB | 318 M |

Ours is under a third of the size and at least three times faster, and it makes more mistakes. XLSR-Mamba can be run too, but the notebook has no results for it yet.

## Quick start

You need Python 3.10 or newer and `ffmpeg`. A GPU with CUDA helps, and the CPU works too.

```bash
pip install -r requirements.txt
# install torch wheel for your CUDA build from pytorch.org first

python -m benchmarking --model filterpass-sap-v5 --dataset asvspoof2019-la
```

Results land in `results/<model>-<dataset>/` and append to `metrics_summary.csv` at repo root.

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

## Get the data

```bash
python scripts/download_asvspoof2019_la.py    # Kaggle (needs kaggle.json)
python scripts/download_codecfake.py --subset A1
python scripts/extract_dfadd.py
```

ASVspoof 2021 LA/DF and In-the-Wild are downloaded manually from their official Zenodo records.

## Run everything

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

## Folders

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
docs/                # pipeline architecture, CLI reference
metrics_summary.csv  # written by your runs, one row each
```

## Docs

- [Commands](docs/cli.md): every option
- [How the pipeline works](docs/benchmarking_pipeline.md): the design, and how to add a model or dataset
