"""Data acquisition, alignment and chronological splitting."""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from .config import EXTERNAL, TICKERS, TIMEZONE, TRAIN_END, VALIDATION_END


@dataclass
class Dataset:
    """Aligned hourly panel.

    Attributes:
        prices: TAN OHLCV bars, shape (n + 1, 5).
        external: Raw bars of each external series.
        features: Model panel indexed by bar start, shape (n, 10).
        train_end: First validation row.
        validation_end: First test row.
    """

    prices: pd.DataFrame
    external: dict
    features: pd.DataFrame
    train_end: int
    validation_end: int

    @property
    def returns(self):
        return self.features["r"].values

    @property
    def price(self):
        return self.prices["Close"].values[1:]

    @property
    def previous_price(self):
        return self.prices["Close"].values[:-1]

    @property
    def test_index(self):
        return self.features.index[self.validation_end:]

    @property
    def fingerprint(self):
        content = self.features.to_csv().encode()
        return hashlib.md5(content).hexdigest()[:8]


def _download(ticker):
    raw = yf.download(ticker, period="730d", interval="1h",
                      auto_adjust=False, prepost=False, progress=False)
    if raw.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    bars = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    index = bars.index
    bars.index = (index.tz_localize(TIMEZONE) if index.tz is None
                  else index.tz_convert(TIMEZONE))
    bars.index.name = "Datetime"
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    bars = bars.dropna(subset=["Close"])
    bars = bars[bars["Close"] > 0]
    finished = bars.index + pd.Timedelta(hours=1)
    return bars[finished <= pd.Timestamp.now(tz=TIMEZONE)]


def _load(config, name):
    """Read the frozen snapshot, downloading only if it does not exist."""
    path = config.data_dir / f"{name}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _download(TICKERS[name]).to_csv(path)
    bars = pd.read_csv(path, index_col="Datetime")
    bars.index = pd.to_datetime(bars.index, utc=True).tz_convert(TIMEZONE)
    return bars


def _bar_end(index, cap_at_close=False):
    end = index + pd.Timedelta(hours=1)
    if cap_at_close:
        # The 15:30 bar covers 30 minutes only.
        close = index.normalize() + pd.Timedelta(hours=16)
        end = end.where(end < close, close)
    return end.tz_convert("UTC").as_unit("ns")


def _build_features(prices, external):
    target_end = pd.DataFrame(
        {"end": _bar_end(prices.index, cap_at_close=True)})
    panel = pd.DataFrame(index=prices.index)
    panel["r"] = np.log(prices["Close"]).diff()
    for name in EXTERNAL:
        bars = external[name]
        right = pd.DataFrame({"end": _bar_end(bars.index),
                              "x": bars["Close"].values})
        # Backward as-of join: only bars completed by the TAN bar end.
        matched = pd.merge_asof(target_end, right.sort_values("end"),
                                on="end", direction="backward")
        level = matched["x"].where(matched["x"] > 0)
        panel[f"x_{name}"] = np.log(level).diff().values
    panel["logvol"] = np.log1p(prices["Volume"]).diff()
    dates = pd.Series(prices.index.date, index=prices.index)
    panel["first_bar"] = (dates != dates.shift()).astype(float)
    panel["hour"] = prices.index.hour
    panel = panel.iloc[1:].copy()
    filled = [f"x_{name}" for name in EXTERNAL] + ["logvol"]
    panel[filled] = panel[filled].fillna(0.0)
    return panel


def load_dataset(config):
    """Load the snapshot and build the aligned panel.

    Args:
        config: Run configuration.

    Returns:
        Dataset with a 70/15/15 chronological split.
    """
    prices = _load(config, "TAN").between_time("09:30", "15:59")
    prices = prices.dropna(subset=["Open", "High", "Low", "Close"])
    external = {name: _load(config, name) for name in EXTERNAL}
    features = _build_features(prices, external)
    n = len(features)
    return Dataset(prices, external, features,
                   int(TRAIN_END * n), int(VALIDATION_END * n))
