"""Neural forecasters, validation-based selection and seed ensembles."""

import hashlib
import json
import logging
import shutil

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import EXTERNAL, expand_grid, set_seed

LOG = logging.getLogger(__name__)


class Recurrent(nn.Module):
    """LSTM or GRU; input (batch, L, k), output (batch,)."""

    def __init__(self, cell, k, units, layers, dropout, **_):
        super().__init__()
        layer = {"LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.rnn = layer(k, units, layers, batch_first=True,
                         dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(units, 1)

    def forward(self, x):
        states, _ = self.rnn(x)
        return self.head(self.drop(states[:, -1])).squeeze(-1)


class DLinear(nn.Module):
    """Linear maps of trend and remainder (Zeng et al., 2023)."""

    def __init__(self, L, kernel, **_):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(L, 1)
        self.season = nn.Linear(L, 1)

    def forward(self, x):
        series = x[:, :, 0]
        # Left padding only, so the moving average stays causal.
        padding = series[:, :1].repeat(1, self.kernel - 1)
        padded = torch.cat([padding, series], 1)[:, None]
        trend = nn.functional.avg_pool1d(padded, self.kernel, 1)[:, 0]
        return (self.trend(trend) + self.season(series - trend)).squeeze(-1)


class PatchTST(nn.Module):
    """Compact univariate patch transformer (Nie et al., 2023)."""

    def __init__(self, L, d_model, layers, dropout, patch=7, stride=7, **_):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patches = (L - patch) // stride + 1
        self.embed = nn.Linear(patch, d_model)
        self.position = nn.Parameter(
            torch.randn(1, n_patches, d_model) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model, 4, 2 * d_model, dropout, batch_first=True,
            activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers)
        self.head = nn.Linear(n_patches * d_model, 1)

    def forward(self, x):
        series = x[:, :, 0]
        # Window-wise normalisation against volatility-level shifts.
        mean = series.mean(1, keepdim=True)
        std = series.std(1, keepdim=True) + 1e-5
        patches = ((series - mean) / std).unfold(1, self.patch, self.stride)
        encoded = self.encoder(self.embed(patches) + self.position)
        return (self.head(encoded.flatten(1)) * std + mean).squeeze(-1)


def _windows(inputs, length):
    """Window i holds rows i .. i+L-1 and predicts row i+L."""
    return np.stack([inputs[t - length:t]
                     for t in range(length, len(inputs))]).astype(np.float32)


def _train(build, x, y, length, a, b, rate, seed, config):
    """Return the best validation MSE and forecasts for rows b onwards."""
    set_seed(seed)
    net = build().to(config.device)
    optimiser = torch.optim.Adam(net.parameters(), lr=rate)
    valid = slice(a - length, b - length)
    best, state, wait = np.inf, None, 0
    for _ in range(config.max_epochs):
        net.train()
        order = torch.randperm(a - length, device=config.device)
        for batch in order.split(config.batch_size):
            optimiser.zero_grad()
            nn.functional.mse_loss(net(x[batch]), y[batch]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
        net.eval()
        with torch.no_grad():
            loss = nn.functional.mse_loss(net(x[valid]), y[valid]).item()
        if loss < best - 1e-6:
            best, wait = loss, 0
            state = {k: v.detach().clone()
                     for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= config.patience:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        forecast = net(x[b - length:]).cpu().numpy()
    return best, forecast


def fit_network(name, inputs, target, a, b, grid, factory, config):
    """Grid search on validation data, then train the seed ensemble.

    Args:
        name: Model label.
        inputs: Array (n, k); standardised with rows before ``a`` only.
        target: Array (n,).
        a: First validation row.
        b: First test row.
        grid: Hyperparameter lists.
        factory: Callable ``factory(k=..., **params)`` returning a module.
        config: Run configuration.

    Returns:
        Forecasts (n_seeds, n_test) and the selected hyperparameters.
    """
    identity = json.dumps(
        [name, grid, config.seeds, config.max_epochs, a, b]).encode()
    key = hashlib.md5(
        identity + inputs.tobytes() + target.tobytes()).hexdigest()[:10]
    filename = f"{name}_{key}.npz"
    grid_file = f"grid_{name}.csv"
    for directory in config.cache_dirs:
        if (directory / filename).exists():
            source = directory.parent / grid_file
            if directory.parent != config.output_dir and source.exists():
                shutil.copy(source, config.output_dir / grid_file)
            stored = np.load(directory / filename, allow_pickle=True)
            LOG.info("%s: cached (%s)", name, directory.parent.name)
            return stored["P"], json.loads(str(stored["cfg"]))
    LOG.info("%s: training", name)

    mean, std = inputs[:a].mean(0), inputs[:a].std(0) + 1e-12
    y_mean, y_std = target[:a].mean(), target[:a].std()
    scaled = (inputs - mean) / std
    y_scaled = (target - y_mean) / y_std
    tensors, results = {}, []

    def prepare(length):
        if length not in tensors:
            tensors[length] = (
                torch.tensor(_windows(scaled, length), device=config.device),
                torch.tensor(y_scaled[length:].astype(np.float32),
                             device=config.device))
        return tensors[length]

    def run(params, seed):
        x, y = prepare(params["L"])
        return _train(lambda: factory(k=inputs.shape[1], **params), x, y,
                      params["L"], a, b, params["lr"], seed, config)

    for params in expand_grid(grid):
        losses = [run(params, s)[0] for s in config.search_seeds]
        results.append({**params, "val_mse": float(np.mean(losses))})
    cache = config.output_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(config.output_dir / grid_file, index=False)
    best = min(results, key=lambda r: r["val_mse"])
    forecasts = np.stack([run(best, s)[1] * y_std + y_mean
                          for s in config.seeds])
    np.savez(cache / filename, P=forecasts,
             cfg=json.dumps(best))
    return forecasts, best


def deep_forecasts(data, config):
    """Run the six return networks.

    Returns:
        Ensemble forecasts, per-seed forecasts and selected settings.
    """
    univariate = data.features[["r"]].values
    columns = ["r", "logvol", "first_bar"] + [f"x_{n}" for n in EXTERNAL]
    multivariate = data.features[columns].values

    def recurrent(cell):
        return lambda **params: Recurrent(cell, **params)

    jobs = [
        ("LSTM", univariate, "rnn", recurrent("LSTM")),
        ("GRU", univariate, "rnn", recurrent("GRU")),
        ("LSTM-X", multivariate, "rnn", recurrent("LSTM")),
        ("GRU-X", multivariate, "rnn", recurrent("GRU")),
        ("DLinear", univariate, "dlinear", DLinear),
        ("PatchTST", univariate, "patchtst", PatchTST),
    ]
    ensemble, per_seed, chosen = {}, {}, {}
    for name, inputs, family, factory in jobs:
        per_seed[name], chosen[name] = fit_network(
            name, inputs, data.returns, data.train_end, data.validation_end,
            config.grid(family), factory, config)
        ensemble[name] = per_seed[name].mean(0)
    return ensemble, per_seed, chosen
