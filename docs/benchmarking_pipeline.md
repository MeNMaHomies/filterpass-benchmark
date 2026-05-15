# Benchmarking Pipeline Architecture

## Overview

The benchmarking pipeline evaluates deepfake audio detection models against labelled datasets. It is designed around two independent plug-and-play axes: **models** and **datasets**. Any model can be evaluated against any dataset without touching shared infrastructure code.

---

## Design Decisions

### 1. Dual adapter pattern (Model + Dataset)

Both models and datasets are abstractions registered in a dictionary that the CLI resolves at runtime. Adding a new model or dataset is a single-file addition plus one registry entry — no edits to the runner.

### 2. `BenchmarkModel` contract

Adapters expose `name`, `load(device)`, `predict(chunks) -> tensor`, optional `parameter_count()`, and an optional `from_cli(cls, args)` classmethod.

- `predict()` returns a 1-D tensor of bonafide scores (not raw logits or probabilities) — normalises output convention across softmax/sigmoid/raw-logit heads.
- `from_cli(cls, args)` builds an instance from parsed CLI args. Default impl constructs with no arguments (`cls()`); adapters needing weights, repo paths, or hyperparameters override it. This keeps per-model wiring inside the adapter file instead of in the runner.

### 3. `DatasetAdapter` contract

- `load_trials(phase)` — returns a flat `list[Trial]` (`utt_id`, `label`, `condition`).
- `audio_path(utt_id)` — isolates file-naming conventions inside the adapter.
- `extra_metrics(scores, trials, phase)` — hook for dataset-specific metrics (ASVspoof uses this for min-tDCF). Default returns `{}`.
- `from_cli(cls, args)` — default impl reads `--eval_dir` / `--keys_dir` overrides; adapters set `DEFAULT_EVAL_DIR` / `DEFAULT_KEYS_DIR` class constants so CLI overrides are optional.

### 4. Per-adapter CLI contract

Adapters own their CLI knowledge through three mechanisms:

- **Class constants** for stable per-adapter paths: `DEFAULT_REPO_NAME` (sibling repo folder), `DEFAULT_EVAL_DIR`, `DEFAULT_KEYS_DIR`.
- **`from_cli(cls, args)`** classmethod for validation (missing required flags) and instantiation.
- **Shared CLI flags** (`--weights_path`, `--eval_dir`, `--keys_dir`) live in `cli.py`; adapters that ignore them simply don't read them in `from_cli`.

The runner never inspects `args.model` to branch on per-model logic.

### 5. EER implemented natively in `metrics.py`

EER (FNR/FPR bisection) is implemented directly in `metrics.py`. `eval_metrics` from the XLSR-Mamba repo is used only for min-tDCF via the ASVspoof adapter's `extra_metrics()` hook.

### 6. Two inference modes: chunked and static

**Chunked mode** (`--chunk_ms N`, default 500):
- Audio split into fixed-length non-overlapping windows of `N` ms.
- Chunks from multiple utterances are cross-buffered into `batch_size` GPU batches.
- Per-utterance score = mean bonafide score across chunks (mean pooling).
- RTF = `inference_time / (n_chunks × chunk_duration_s)` per batch.
- Emulates real-time streaming deployment.

**Static mode** (`--static`):
- Full audio file loaded, one forward pass per utterance (variable length, no cross-utterance batching).
- RTF = `inference_time / utterance_duration_s` per utterance.
- Matches published SOTA paper protocols — use this for apples-to-apples EER comparisons.

### 7. VAD filtering and overlapping sliding window

- **VAD** (`--use_vad`, `--vad_mode 0-3`): WebRTC VAD on 30ms frames; non-speech frames are discarded before chunking. Applies in both modes.
- **Overlap** (`--overlap 0-99`): Sliding-window overlap percentage in chunked mode. `0` = non-overlapping.

Both wired through `BenchmarkConfig` → `build_loader()` → worker functions; the inference loop is unaware of how chunks were produced.

### 8. `BenchmarkConfig` holds only inference execution state

Dataset paths and model architecture args belong to their adapters. `BenchmarkConfig` only carries parameters that affect how inference is executed:

| Field | Default | Description |
|---|---|---|
| `out_dir` | — | Output directory |
| `phase` | `"eval"` | Dataset partition |
| `batch_size` | 32 | GPU mini-batch size (chunked mode) |
| `num_workers` | 8 | DataLoader worker processes |
| `static` | `False` | Full-utterance mode, no chunking |
| `chunk_ms` | 500 | Chunk duration in ms (chunked mode only) |
| `vad` | `False` | Enable WebRTC VAD silence filtering |
| `vad_mode` | 2 | VAD aggressiveness 0–3 |
| `overlap_pct` | 0 | Sliding window overlap percentage |

`chunk_samples` is a computed property: `int(TARGET_SR * chunk_ms / 1000)`.

### 9. CLI / runner / entrypoint separation

- `__main__.py` is a 30-line entrypoint: parse args, dispatch to `runner.run(args)`.
- `cli.py` owns `argparse` setup.
- `runner.py` owns orchestration: build adapters, set up device, run inference, emit reports.

This keeps each module ≤ ~135 lines and makes the wiring easy to follow.

### 10. `reporter.py` is pure I/O, reflects run configuration

Receives fully-computed dicts and writes stdout, `summary.txt`, `metrics_summary.csv`. Aware of `chunk_ms` and `static` so headers, latency targets, and CSV rows accurately describe the run.

---

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `__main__.py` | Entrypoint — parses args, dispatches to `runner.run` |
| `cli.py` | `argparse` setup |
| `runner.py` | Build model + dataset adapters, run inference, emit reports |
| `paths.py` | `FILTERPASS_DIR`, `abs_path()`, `sibling_repo()` |
| `config.py` | `BenchmarkConfig` + audio constants (`TARGET_SR`, `CHUNK_SAMPLES`) |
| `base/model_base.py` | `BenchmarkModel` ABC including `from_cli` default |
| `base/dataset_base.py` | `DatasetAdapter` ABC + `Trial` dataclass; default `from_cli` |
| `models/__init__.py` | Model registry: CLI name → adapter class |
| `models/filterpass_sap_v5.py` | Filterpass SAP v5 — HuggingFace weights, no CLI args |
| `models/xlsr_mamba.py` | XLSR-Mamba — sibling repo `../XLSR-Mamba` |
| `models/wav2vec2_aasist.py` | Wav2Vec2-AASIST — sibling repo `../SSL_Anti-spoofing`, `--weights_path` required |
| `models/nes2net.py` | Nes2Net — sibling repo `../Nes2Net_ASVspoof_ITW`, `--weights_path` required |
| `models/tcm.py` | TCM — sibling repo `../tcm_add`, `--weights_path` required |
| `models/legacy/` | Archived adapters (not in registry) |
| `datasets/__init__.py` | Dataset registry: CLI name → adapter class |
| `datasets/asvspoof2021_la.py` | ASVspoof 2021 LA — CM keys + min-tDCF |
| `audio_loader.py` | `UtteranceDataset`, VAD, sliding-window chunking, `build_loader()` |
| `inference.py` | Static and chunked inference loops, RTF timing, score aggregation |
| `metrics.py` | EER, AUC-ROC, FAR/FRR, classification metrics, RTF stats |
| `reporter.py` | Stdout, `scores.txt`, `summary.txt`, `metrics_summary.csv` |

---

## Pipeline Visualisation

```mermaid
flowchart TD
    CLI["__main__.py"] --> CLIBUILD["cli.build_parser()"]
    CLIBUILD --> RUNNER["runner.run(args)"]

    subgraph Adapters["Plug-and-play adapters"]
        MR["Model Registry\nmodels/__init__.py"]
        DR["Dataset Registry\ndatasets/__init__.py"]
        MA["BenchmarkModel\nbase/model_base.py"]
        DA["DatasetAdapter\nbase/dataset_base.py"]
        MR -->|resolves| MA
        DR -->|resolves| DA
    end

    subgraph ModelAdapters["Model adapters (models/)"]
        M1["filterpass_sap_v5.py"]
        M2["xlsr_mamba.py"]
        M3["wav2vec2_aasist.py"]
        M4["nes2net.py"]
        M5["tcm.py"]
    end

    subgraph DatasetAdapters["Dataset adapters (datasets/)"]
        D1["asvspoof2021_la.py"]
    end

    MA -.->|from_cli, load, predict| M1
    MA -.->|from_cli, load, predict| M2
    MA -.->|from_cli, load, predict| M3
    MA -.->|from_cli, load, predict| M4
    MA -.->|from_cli, load, predict| M5
    DA -.->|from_cli, load_trials| D1

    RUNNER --> MR
    RUNNER --> DR

    DA -->|"load_trials(phase) → list[Trial]"| Trials["Trial list\n{utt_id, label, condition}"]
    DA -->|"audio_path(utt_id) → str"| Paths["FLAC paths"]

    Paths --> AL

    subgraph Loading["audio_loader.py"]
        AL["UtteranceDataset\nDataLoader workers"]
        AL -->|"read → resample → mono"| NORM["Peak normalise"]
        NORM --> VAD
        VAD["Optional VAD filter\nWebRTC 30ms frames"]
        VAD --> MODE{{"--static?"}}
        MODE -->|"Yes"| STATIC["_load_static()\nfull audio"]
        MODE -->|"No"| CHUNK["_load_and_chunk()\n--chunk_ms · --overlap"]
        CHUNK -->|"(utt_id, Tensor[N, chunk_samples])"| OutC["Chunked audio"]
        STATIC -->|"(utt_id, Tensor[full_samples])"| OutS["Full utterance"]
    end

    MA -->|"load(device)"| GPU["Model on GPU"]

    subgraph InferenceLoop["inference.py — run_inference()"]
        OutC --> CINF["Chunked path\ncross-utterance batching\nmean score pooling"]
        OutS --> SINF["Static path\none forward pass per file"]
    end

    GPU --> CINF
    GPU --> SINF

    CINF --> Scores["all_scores"]
    SINF --> Scores
    CINF --> RTF["all_rtf"]
    SINF --> RTF

    Scores --> MET
    Trials --> MET
    RTF --> MET

    subgraph MetricsLayer["metrics.py"]
        MET["compute_detection_metrics()\nEER · AUC-ROC · FAR/FRR · F1\nper-condition EER"]
        RTFS["compute_rtf_stats(chunk_ms)"]
    end

    DA -->|"extra_metrics()"| EXTRA["min-tDCF (LA only)"]

    MET --> REP
    RTFS --> REP
    EXTRA --> REP

    subgraph Reporting["reporter.py"]
        REP["print_results"]
        WSCORES["scores.txt"]
        WSUM["summary.txt"]
        WCSV["metrics_summary.csv"]
    end
```

---

## CLI Reference

Invoke via `python -m benchmarking`.

### Required

| Flag | Type | Description |
|---|---|---|
| `--model` | `str` | Adapter to run. Values: `xlsr-mamba`, `filterpass-sap-v5`, `wav2vec2-aasist`, `nes2net`, `tcm`. |
| `--dataset` | `str` | Dataset adapter. Values: `asvspoof2021-la`. |

### Path Overrides (optional)

Datasets define `DEFAULT_EVAL_DIR` / `DEFAULT_KEYS_DIR` class constants. CLI overrides are optional.

| Flag | Default | Description |
|---|---|---|
| `--eval_dir` | adapter default | Override eval audio directory. |
| `--keys_dir` | adapter default | Override keys/metadata directory. |
| `--out_dir` | `results/<model>-<dataset>` | Output directory. |

### Core Options

| Flag | Type | Default | Description |
|---|---|---|---|
| `--batch_size` | `int` | `32` | GPU mini-batch size (chunked mode). |
| `--num_workers` | `int` | `4` | DataLoader worker processes. `0` = synchronous (debugging). |

### Inference Mode

| Flag | Type | Default | Description |
|---|---|---|---|
| `--chunk_ms` | `int` | `500` | Chunk duration in ms. Ignored when `--static` is set. |
| `--static` | `flag` | off | Full-utterance mode. Each file = one variable-length forward pass. Matches published SOTA protocols. |

### Model-Specific

| Flag | Type | Default | Used by | Description |
|---|---|---|---|---|
| `--weights_path` | `path` | — | `wav2vec2-aasist`, `nes2net`, `tcm` | Fine-tuned checkpoint (`.pth` / `.pt`). **Required** for these models. |

Repo paths and architecture hyperparameters (emb_size, num_encoders, xlsr_dir) are now baked into adapter class constants — no CLI flags needed.

### VAD and Overlap

| Flag | Type | Default | Description |
|---|---|---|---|
| `--use_vad` | `flag` | off | WebRTC VAD silence filter, 30ms frames. Applies in both modes. |
| `--vad_mode` | `int` 0–3 | `2` | VAD aggressiveness. `0` lenient, `3` aggressive. |
| `--overlap` | `int` 0–99 | `0` | Sliding-window overlap percentage. Chunked mode only. |

---

## Sample Usage

```bash
# filterpass-sap-v5 on default dataset paths (chunked, 500ms, no VAD)
python -m benchmarking --model filterpass-sap-v5 --dataset asvspoof2021-la

# Override eval paths
python -m benchmarking \
    --model filterpass-sap-v5 \
    --dataset asvspoof2021-la \
    --eval_dir data/ASVspoof2021_DF_eval/flac \
    --keys_dir data/keys/DF

# Static mode — matches published EER protocols
python -m benchmarking --model filterpass-sap-v5 --dataset asvspoof2021-la --static

# Model requiring weights checkpoint
python -m benchmarking \
    --model nes2net \
    --dataset asvspoof2021-la \
    --weights_path model_weights/nes2net.pth

# VAD + 80% overlap
python -m benchmarking \
    --model xlsr-mamba \
    --dataset asvspoof2021-la \
    --use_vad --vad_mode 2 --overlap 80
```

---

## Adding a New Model

```python
# benchmarking/models/fake_mamba.py
import torch
from ..base.model_base import BenchmarkModel

class FakeMamba(BenchmarkModel):
    DEFAULT_REPO_NAME = "FakeMamba"

    def __init__(self, repo_path: str):
        self._repo_path = repo_path
        self._model = None

    @classmethod
    def from_cli(cls, args):
        from ..paths import sibling_repo
        return cls(repo_path=sibling_repo(cls.DEFAULT_REPO_NAME))

    @property
    def name(self) -> str:
        return "Fake-Mamba"

    def load(self, device: torch.device) -> None:
        ...

    def predict(self, chunks: torch.Tensor) -> torch.Tensor:
        return self._model(chunks)[:, 1]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self._model.parameters())
```

```python
# benchmarking/models/__init__.py
from .fake_mamba import FakeMamba

REGISTRY: dict[str, type] = {
    "xlsr-mamba": XLSRMamba,
    "filterpass-sap-v5": FilterpassSAPv5,
    "wav2vec2-aasist": Wav2Vec2Aasist,
    "nes2net": Nes2Net,
    "tcm": TCM,
    "fake-mamba": FakeMamba,   # new
}
```

```bash
python -m benchmarking --model fake-mamba --dataset asvspoof2021-la
```

If the adapter takes no CLI args (e.g. weights live on HF), skip the `from_cli` override entirely — the default in `BenchmarkModel` does `cls()`.

---

## Adding a New Dataset

```python
# benchmarking/datasets/in_the_wild.py
import os
import pandas as pd
from ..base.dataset_base import DatasetAdapter, Trial

class InTheWild(DatasetAdapter):
    DEFAULT_EVAL_DIR = "data/in-the-wild/flac"
    DEFAULT_KEYS_DIR = "data/in-the-wild/meta.csv"

    def __init__(self, eval_dir=None, keys_dir=None):
        self._eval_dir = eval_dir or self.DEFAULT_EVAL_DIR
        self._meta_csv = keys_dir or self.DEFAULT_KEYS_DIR

    @property
    def name(self) -> str:
        return "In-the-Wild"

    def load_trials(self, phase: str) -> list[Trial]:
        df = pd.read_csv(self._meta_csv)
        return [
            Trial(utt_id=row.utt_id, label=row.label, condition=row.condition)
            for _, row in df.iterrows()
        ]

    def audio_path(self, utt_id: str) -> str:
        return os.path.join(self._eval_dir, utt_id + ".flac")
```

```python
# benchmarking/datasets/__init__.py
from .in_the_wild import InTheWild

REGISTRY: dict[str, type] = {
    "asvspoof2021-la": ASVspoof2021LA,
    "in-the-wild": InTheWild,   # new
}
```

```bash
python -m benchmarking --model xlsr-mamba --dataset in-the-wild
```

The default `from_cli` in `DatasetAdapter` already handles `--eval_dir` / `--keys_dir` overrides, so no override needed unless the adapter requires additional CLI flags.
