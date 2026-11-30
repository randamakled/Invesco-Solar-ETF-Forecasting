"""Accuracy measures, forecast-comparison tests and economic value."""

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller

from .config import BARS_PER_YEAR, COSTS_BPS


def _newey_west_variance(d):
    d = d - d.mean()
    n = len(d)
    lags = int(4 * (n / 100) ** (2 / 9))
    variance = d @ d / n
    for k in range(1, lags + 1):
        weight = 1 - k / (lags + 1)
        variance += 2 * weight * (d[k:] @ d[:-k]) / n
    return variance


def diebold_mariano(loss_a, loss_b):
    """Two-sided DM test with the Harvey-Leybourne-Newbold correction.

    Returns:
        (statistic, p-value); a negative statistic favours model ``a``.
    """
    d = loss_a - loss_b
    n = len(d)
    if np.allclose(d, 0):
        return np.nan, np.nan
    statistic = (d.mean() / np.sqrt(_newey_west_variance(d) / n)
                 * np.sqrt((n - 1) / n))
    return statistic, 2 * stats.t.sf(abs(statistic), n - 1)


def clark_west(actual, forecast):
    """One-sided test against the zero-return forecast."""
    adjusted = actual ** 2 - ((actual - forecast) ** 2 - forecast ** 2)
    if np.allclose(adjusted, 0):
        return np.nan
    variance = _newey_west_variance(adjusted) / len(adjusted)
    return stats.norm.sf(adjusted.mean() / np.sqrt(variance))


def pesaran_timmermann(actual, forecast):
    """One-sided directional test; undefined for constant-sign forecasts."""
    up = (actual > 0).astype(float)
    predicted = (forecast > 0).astype(float)
    n = len(actual)
    py, pf = up.mean(), predicted.mean()
    if pf in (0, 1) or py in (0, 1):
        return np.nan
    hit = (up == predicted).mean()
    expected = py * pf + (1 - py) * (1 - pf)
    var_hit = expected * (1 - expected) / n
    var_expected = (
        ((2 * py - 1) ** 2 * pf * (1 - pf)
         + (2 * pf - 1) ** 2 * py * (1 - py)) / n
        + 4 * py * pf * (1 - py) * (1 - pf) / n ** 2)
    if var_hit <= var_expected:
        return np.nan
    return stats.norm.sf((hit - expected) / np.sqrt(var_hit - var_expected))


def pairwise_dm(losses):
    names = list(losses)
    return pd.DataFrame(
        [[diebold_mariano(losses[a], losses[b])[1] for b in names]
         for a in names], index=names, columns=names)


def confidence_set(losses, block, replications, seed):
    """90% model confidence set p-values (Hansen et al., 2011)."""
    mcs = MCS(pd.DataFrame(losses), size=0.10, reps=replications,
              block_size=block, seed=seed)
    mcs.compute()
    return mcs.pvalues


def holm(p_values):
    """Holm family-wise adjustment, ignoring undefined entries."""
    adjusted = pd.Series(np.nan, index=p_values.index)
    valid = p_values.dropna()
    adjusted[valid.index] = multipletests(valid.values, method="holm")[1]
    return adjusted


def stationarity_table(data):
    train = slice(None, data.train_end)
    rows = []
    for label, series in [("log price", np.log(data.price[train])),
                          ("log return", data.returns[train])]:
        result = adfuller(series, autolag="AIC")
        rows.append({"series": label, "ADF": result[0], "p": result[1],
                     **result[4]})
    return pd.DataFrame(rows).set_index("series")


def price_errors(data, forecasts):
    start = data.validation_end
    previous, actual = data.previous_price[start:], data.price[start:]
    return {name: actual - previous * np.exp(f)
            for name, f in forecasts.items()}


def point_metrics(data, forecast, mask=slice(None)):
    start = data.validation_end
    actual_return = data.returns[start:]
    previous, actual = data.previous_price[start:], data.price[start:]
    error = (actual - previous * np.exp(forecast))[mask]
    if np.allclose(forecast, 0):
        direction = np.nan
    else:
        direction = 100 * np.mean(
            np.sign(forecast[mask]) == np.sign(actual_return[mask]))
    return {"MAE": np.abs(error).mean(),
            "RMSE": np.sqrt((error ** 2).mean()),
            "MAPE %": 100 * np.mean(np.abs(error) / actual[mask]),
            "DirAcc %": direction}


def accuracy_table(data, forecasts):
    """Accuracy and tests against the driftless random walk."""
    actual = data.returns[data.validation_end:]
    errors = price_errors(data, forecasts)
    rows = {}
    for name, forecast in forecasts.items():
        squared = diebold_mariano(errors[name] ** 2, errors["Naive"] ** 2)
        absolute = diebold_mariano(np.abs(errors[name]),
                                   np.abs(errors["Naive"]))
        rows[name] = {
            **point_metrics(data, forecast),
            "PT p": pesaran_timmermann(actual, forecast),
            "DM p (SE vs Naive)": squared[1],
            "DM stat (SE)": squared[0],
            "DM p (AE vs Naive)": absolute[1],
            "CW p": clark_west(actual, forecast)}
    table = pd.DataFrame(rows).T
    for column in ["DM p (SE vs Naive)", "DM p (AE vs Naive)", "CW p"]:
        table[f"Holm {column}"] = holm(table[column])
    return table.sort_values("RMSE")


def seed_table(data, per_seed, seeds):
    rows = [{"model": name, "seed": seed, **point_metrics(data, paths[k])}
            for name, paths in per_seed.items()
            for k, seed in enumerate(seeds)]
    frame = pd.DataFrame(rows).drop(columns="seed")
    return frame.groupby("model").agg(["mean", "std"])


def overnight_table(data, forecasts):
    """First bar of the day (contains the overnight gap) versus the rest."""
    first = data.features["first_bar"].values[
        data.validation_end:].astype(bool)
    errors = price_errors(data, forecasts)
    rows = {}
    for name, forecast in forecasts.items():
        total = np.sum(errors[name] ** 2)
        for label, mask in [("first bar", first), ("later bars", ~first)]:
            share = np.sum(errors[name][mask] ** 2) / total
            rows[(name, label)] = {
                **point_metrics(data, forecast, mask),
                "n": int(mask.sum()), "SSE share %": 100 * share}
    return pd.DataFrame(rows).T.astype({"n": int})


def trading_performance(simple_returns, position, cost_bps):
    """Net performance of a position series in {-1, 0, 1}.

    Returns:
        Metric dictionary and the wealth path, shape (n_test,).
    """
    turnover = np.abs(np.diff(np.concatenate([[0], position])))
    net = position * simple_returns - turnover * cost_bps / 1e4
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.maximum(wealth, 1))
    volatility = net.std()
    sharpe = (net.mean() / volatility * np.sqrt(BARS_PER_YEAR)
              if volatility > 0 else np.nan)
    annual = wealth[-1] ** (BARS_PER_YEAR / len(net)) - 1
    metrics = {
        "annual return %": 100 * annual,
        "total return %": 100 * (wealth[-1] - 1),
        "Sharpe": sharpe,
        "max drawdown %": 100 * (wealth / peak - 1).min(),
        "turnover": turnover.sum(),
        "short share %": 100 * np.mean(position < 0)}
    return metrics, wealth


def trading_positions(forecasts):
    positions = {name: np.sign(f) for name, f in forecasts.items()
                 if name != "Naive"}
    length = len(next(iter(forecasts.values())))
    positions["Buy & hold"] = np.ones(length)
    return positions


def economic_table(data, forecasts):
    simple = np.exp(data.returns[data.validation_end:]) - 1
    rows = [{"model": name, "cost_bps": cost,
             **trading_performance(simple, position, cost)[0]}
            for name, position in trading_positions(forecasts).items()
            for cost in COSTS_BPS]
    return pd.DataFrame(rows)


def volatility_losses(actual, forecasts):
    qlike = {m: actual / f - np.log(actual / f) - 1
             for m, f in forecasts.items()}
    squared = {m: (actual - f) ** 2 for m, f in forecasts.items()}
    return qlike, squared


def volatility_table(actual, forecasts):
    """Losses with DM tests against both volatility benchmarks."""
    qlike, squared = volatility_losses(actual, forecasts)
    rows = {}
    for name, forecast in forecasts.items():
        rows[name] = {
            "MSE": squared[name].mean(),
            "MAE": np.abs(actual - forecast).mean(),
            "QLIKE": qlike[name].mean()}
        for benchmark in ["HAR-RV", "RW"]:
            for label, loss in [("QLIKE", qlike), ("MSE", squared)]:
                rows[name][f"DM p ({label} vs {benchmark})"] = (
                    diebold_mariano(loss[name], loss[benchmark])[1])
    return pd.DataFrame(rows).T.sort_values("QLIKE")
