"""
Model-agnostic, dataset-agnostic benchmark CLI.

Usage:
    python -m benchmarking --model xlsr-mamba --dataset asvspoof2021-la
    python -m benchmarking --model xlsr-mamba --dataset asvspoof2021-la \\
        --eval_dir <override> --keys_dir <override>

Adding a new model:
    1. Implement BenchmarkModel in benchmarking/models/<name>.py
       (override `from_cli(cls, args)` if it needs CLI-supplied paths)
    2. Register it in benchmarking/models/__init__.py

Adding a new dataset:
    1. Implement DatasetAdapter in benchmarking/datasets/<name>.py
       (set DEFAULT_EVAL_DIR / DEFAULT_KEYS_DIR or override `from_cli`)
    2. Register it in benchmarking/datasets/__init__.py
"""

from .cli import build_parser
from .runner import run


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
