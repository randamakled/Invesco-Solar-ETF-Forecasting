"""Daily realised-variance forecasting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model

from .deep import Recurrent, fit_network


@dataclass
class VolatilityResult:
    actual: pd.Series
    forecasts: dict
    har_coefficients: dict
    summaries: dict
    chosen: dict


def _daily_panel(data):
    features = data.features
    day = pd.Index(features.index.date)
    daily = pd.DataFrame({"RV": (features["r"] ** 2).groupby(day).sum()})
    daily["ret"] = features["r"].groupby(day).sum()
    daily = daily.iloc[1:]  # First day lacks the overnight return.
    daily["RV"] = daily["RV"].clip(lower=1e-10)

    extra = pd.DataFrame(index=daily.index)
    for name in ["SPY", "ICLN", "OIL", "TNX"]:
        squared = (features[f"x_{name}"] ** 2).groupby(day).sum()
        extra[f"lrv_{name}"] = np.log(squared + 1e-10).reindex(daily.index)
    vix = data.external["VIX"].between_time("09:00", "15:59")["Close"]
    extra["lvix"] = np.log(
        vix.groupby(vix.index.date).last()).reindex(daily.index).ffill()
    volume = data.prices["Volume"]
    extra["lvolume"] = np.log(
        volume.groupby(data.prices.index.date).sum() + 1).reindex(daily.index)
    return daily, extra.ffill().fillna(0)


def _conditional_variance(returns, train_days, volatility):
    """One-day-ahead variance from training-sample parameters."""
    scaled = returns * 100
    asymmetry = {"o": 1} if volatility == "EGARCH" else {}
    result = arch_model(
        scaled, mean="Constant", vol=volatility, p=1, q=1, dist="t",
        rescale=False, **asymmetry).fit(last_obs=train_days, disp="off")
    params = result.params
    mu, omega = params["mu"], params["omega"]
    alpha, beta = params["alpha[1]"], params["beta[1]"]
    # Explicit recursion: library filtering initialises from all observations.
    variance = np.empty(len(scaled))
    if volatility == "GARCH":
        squared = (scaled - mu) ** 2
        variance[0] = squared[:train_days].mean()
        for t in range(1, len(scaled)):
            variance[t] = (omega + alpha * squared[t - 1]
                           + beta * variance[t - 1])
    else:
        gamma = params["gamma[1]"]
        log_variance = np.empty(len(scaled))
        log_variance[0] = np.log(np.var(scaled[:train_days]))
        for t in range(1, len(scaled)):
            z = (scaled[t - 1] - mu) / np.exp(log_variance[t - 1] / 2)
            log_variance[t] = (
                omega + alpha * (abs(z) - np.sqrt(2 / np.pi)) + gamma * z
                + beta * log_variance[t - 1])
        variance = np.exp(log_variance)
    return variance / 1e4, result


def volatility_forecasts(data, config):
    """Forecast daily realised variance with seven models.

    Returns:
        VolatilityResult; each forecast has shape (n_test_days,).
    """
    daily, extra = _daily_panel(data)
    index = data.features.index
    # The day straddling each boundary is assigned to the earlier sample.
    train_days = int(
        (daily.index <= index[data.train_end - 1].date()).sum()) - 1
    valid_days = int(
        (daily.index <= index[data.validation_end - 1].date()).sum())
    realised = daily["RV"].values
    log_rv = np.log(daily["RV"])
    forecasts = {"RW": daily["RV"].shift(1).values[valid_days:]}
    coefficients, summaries, chosen = {}, {}, {}

    har = pd.DataFrame({
        "d": log_rv.shift(1),
        "w": np.log(daily["RV"].shift(1).rolling(5).mean()),
        "m": np.log(daily["RV"].shift(1).rolling(22).mean())})
    sample = slice(22, train_days)
    residual_variance = {}
    for name, design in [("HAR-RV", har),
                         ("HAR-X", har.join(extra.shift(1)))]:
        x = np.column_stack([np.ones(len(design)), design.values])
        beta = np.linalg.lstsq(x[sample], log_rv.values[sample],
                               rcond=None)[0]
        residual_variance[name] = np.var(
            log_rv.values[sample] - x[sample] @ beta)
        # Log-normal correction for the conditional mean in levels.
        forecasts[name] = np.exp(
            x[valid_days:] @ beta + residual_variance[name] / 2)
        coefficients[name] = pd.Series(
            beta, index=["const"] + list(design.columns))

    def add_garch(name):
        variance, summaries[name] = _conditional_variance(
            daily["ret"].values, train_days, name)
        # Rescale to the realised-variance proxy using training days only.
        scale = realised[:train_days].mean() / variance[:train_days].mean()
        forecasts[name] = variance[valid_days:] * scale

    add_garch("GARCH")
    for name, inputs in [
            ("LSTM-vol", log_rv.values[:, None]),
            ("LSTM-vol-X",
             np.column_stack([log_rv.values, extra.values]))]:
        paths, chosen[name] = fit_network(
            name, inputs, log_rv.values, train_days, valid_days,
            config.grid("volatility"),
            lambda **params: Recurrent("LSTM", **params), config)
        correction = residual_variance["HAR-RV"] / 2
        forecasts[name] = np.exp(paths + correction).mean(0)
    add_garch("EGARCH")
    return VolatilityResult(daily["RV"].iloc[valid_days:], forecasts,
                            coefficients, summaries, chosen)
