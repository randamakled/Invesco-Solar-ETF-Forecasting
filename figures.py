"""Publication figures (vector PDF and 300 dpi PNG)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import trading_performance, trading_positions  # noqa: E402

# Line style varies with colour so that curves remain separable in print.
STYLES = ["-", "--", ":", "-."]


def _save(figure, directory, name):
    figure.tight_layout()
    for suffix in ["pdf", "png"]:
        figure.savefig(directory / f"{name}.{suffix}", dpi=300)
    plt.close(figure)


def plot_data(data, directory):
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(data.features.index, data.price, color="black", lw=0.8)
    axes[0].set_ylabel("Close (USD)")
    axes[1].plot(data.features.index, data.returns, color="black", lw=0.5)
    axes[1].set_ylabel("Hourly log return")
    for axis in axes:
        for row in [data.train_end, data.validation_end]:
            axis.axvline(data.features.index[row], color="tab:red", ls="--",
                         lw=0.8)
    _save(figure, directory, "fig_price_returns")


def plot_forecasts(data, forecasts, directory):
    start = data.validation_end
    previous, actual = data.previous_price[start:], data.price[start:]
    shown = ["ARIMA", "AR-EGARCH", "LSTM", "GRU", "Chronos-2"]
    shown = [name for name in shown if name in forecasts]
    figure, axes = plt.subplots(len(shown), 1, sharex=True,
                                figsize=(10, 2.4 * len(shown)))
    for axis, name in zip(np.atleast_1d(axes), shown):
        axis.plot(actual, color="black", lw=0.9, label="Actual")
        axis.plot(previous * np.exp(forecasts[name]), color="tab:red",
                  lw=0.7, ls="--", label=name)
        axis.set_ylabel("USD")
        axis.legend(frameon=False)
    np.atleast_1d(axes)[-1].set_xlabel("Test bar")
    _save(figure, directory, "fig_forecasts")


def plot_wealth(data, forecasts, directory, cost_bps=5):
    simple = np.exp(data.returns[data.validation_end:]) - 1
    figure, axis = plt.subplots(figsize=(10, 5.5))
    positions = trading_positions(forecasts)
    for i, (name, position) in enumerate(positions.items()):
        wealth = trading_performance(simple, position, cost_bps)[1]
        benchmark = name == "Buy & hold"
        axis.plot(data.test_index, wealth, label=name,
                  color="black" if benchmark else None,
                  ls="-" if benchmark else STYLES[i % len(STYLES)],
                  lw=2.2 if benchmark else 1)
    axis.set_ylabel(f"Wealth ({cost_bps} bps cost)")
    axis.legend(ncol=3, fontsize=7, frameon=False)
    _save(figure, directory, "fig_cumulative_returns")


def plot_volatility(result, directory):
    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.plot(result.actual.index, result.actual.values, color="black",
              label="Realised variance")
    for i, (name, forecast) in enumerate(result.forecasts.items()):
        if name != "RW":
            axis.plot(result.actual.index, forecast, lw=1, label=name,
                      ls=STYLES[i % len(STYLES)])
    axis.set_yscale("log")
    axis.set_ylabel("Daily variance")
    axis.legend(ncol=4, fontsize=8, frameon=False)
    _save(figure, directory, "fig_volatility")
