"""
Entry point for running experiments from the command line.

Usage:
    PYTHONPATH=. python -m src.experiments.runner configs/lstm_experiment.yaml
    PYTHONPATH=. python -m src.experiments.runner  # uses default config
"""

from __future__ import annotations

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

from src.experiments.config import ExperimentConfig
from src.experiments.runner import ExperimentRunner


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/lstm_experiment.yaml"
    cfg = ExperimentConfig.from_yaml(config_path)
    runner = ExperimentRunner(cfg)
    summary = runner.run()
    summary.print_table()


if __name__ == "__main__":
    main()
