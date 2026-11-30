"""Experiment settings shared by all modules."""

import itertools
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

TIMEZONE = "America/New_York"
TICKERS = {
    "TAN": "TAN", "SPY": "SPY", "QQQ": "QQQ", "ICLN": "ICLN",
    "OIL": "CL=F", "VIX": "^VIX", "TNX": "^TNX",
}
EXTERNAL = [name for name in TICKERS if name != "TAN"]
TRAIN_END, VALIDATION_END = 0.70, 0.85
BARS_PER_YEAR = 252 * 7
FOUNDATION_CONTEXT = 512
COSTS_BPS = (0, 1, 2, 5, 10)
NETWORKS = ("LSTM", "GRU", "LSTM-X", "GRU-X", "DLinear", "PatchTST")


@dataclass(frozen=True)
class Config:
    """Run configuration; ``quick`` is a smoke test, never for reporting."""

    root: Path
    quick: bool = False
    skip_foundation: bool = False
    seed: int = 0

    @property
    def data_dir(self):
        return self.root / "data"

    @property
    def output_dir(self):
        name = "results_unified_quick" if self.quick else "results_unified"
        return self.root / name

    @property
    def cache_dirs(self):
        """Own cache first, then the cache of the earlier notebook run."""
        earlier = "results_quick" if self.quick else "results_final"
        return [self.output_dir / "cache", self.root / earlier / "cache"]

    @property
    def seeds(self):
        return [0, 1] if self.quick else [0, 1, 2, 3, 4]

    @property
    def search_seeds(self):
        return [0]

    @property
    def max_epochs(self):
        return 5 if self.quick else 100

    @property
    def patience(self):
        return 2 if self.quick else 10

    @property
    def batch_size(self):
        return 64

    @property
    def mcs_replications(self):
        return 1000 if self.quick else 10000

    @property
    def device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"

    def grid(self, family):
        """Hyperparameter space; key order is part of the cache identifier."""
        if self.quick:
            return {
                "rnn": {"L": [7, 14], "layers": [1], "units": [32],
                        "dropout": [0.0], "lr": [1e-3]},
                "dlinear": {"L": [35], "kernel": [7], "lr": [1e-3]},
                "patchtst": {"L": [35], "d_model": [32], "layers": [1],
                             "dropout": [0.0], "lr": [1e-3]},
                "volatility": {"L": [5], "layers": [1], "units": [16],
                               "dropout": [0.0], "lr": [1e-3]},
            }[family]
        return {
            "rnn": {"L": [7, 14, 35, 70], "layers": [1, 2],
                    "units": [32, 64], "dropout": [0.0, 0.2],
                    "lr": [1e-3, 1e-4]},
            "dlinear": {"L": [35, 70, 140], "kernel": [7, 14, 35],
                        "lr": [1e-3, 1e-4]},
            "patchtst": {"L": [35, 70, 140], "d_model": [32, 64],
                         "layers": [1, 2], "dropout": [0.0, 0.2],
                         "lr": [1e-3, 1e-4]},
            "volatility": {"L": [5, 10, 22], "layers": [1],
                           "units": [8, 16, 32], "dropout": [0.0, 0.2],
                           "lr": [1e-2, 1e-3]},
        }[family]


def expand_grid(grid):
    return [dict(zip(grid, values))
            for values in itertools.product(*grid.values())]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN autotuning selects kernels non-deterministically.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
