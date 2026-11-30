"""Reproduce every table and figure of the study.

Example:
    python main.py --root TAN_project
"""

import argparse
import json
import logging
import platform
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from src import evaluation, figures
from src.config import NETWORKS, Config, set_seed
from src.data import load_dataset
from src.deep import deep_forecasts
from src.foundation import foundation_forecasts
from src.ml import machine_learning_forecasts
from src.statistical import (ar_garch_forecast, arima_forecast,
                             naive_and_drift)
from src.volatility import volatility_forecasts

LOG = logging.getLogger("tan")
ML_ORDER = ["Ridge", "LightGBM", "Ridge-X", "LightGBM-X"]


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("TAN_project"),
                        help="folder holding data/ and the result folders")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test with a reduced search")
    parser.add_argument("--skip-foundation", action="store_true")
    args = parser.parse_args()
    return Config(args.root, args.quick, args.skip_foundation)


def forecast_returns(data, config):
    forecasts = naive_and_drift(data)
    forecasts["ARIMA"], order, arima = arima_forecast(data, config)
    forecasts["AR-GARCH"], garch = ar_garch_forecast(data, "GARCH")
    LOG.info("ARIMA order for log price: %s", order)
    ml, chosen = machine_learning_forecasts(data, config)
    forecasts.update({name: ml[name] for name in ML_ORDER})
    deep, per_seed, deep_chosen = deep_forecasts(data, config)
    forecasts.update({name: deep[name] for name in NETWORKS})
    chosen.update(deep_chosen)
    if not config.skip_foundation:
        forecasts.update(foundation_forecasts(data, config))
    # Appended last to keep the column order of the earlier results.
    forecasts["AR-EGARCH"], egarch = ar_garch_forecast(data, "EGARCH")
    summaries = {
        "arima": f"order {order}\n{arima.summary()}",
        "argarch": str(garch.summary()),
        "aregarch": str(egarch.summary())}
    return forecasts, per_seed, chosen, summaries


def export(table, directory, name):
    table.to_csv(directory / f"{name}.csv")
    body = table.to_latex(float_format="%.4f", na_rep="--", escape=True)
    (directory / f"{name}.tex").write_text(body, encoding="utf-8")


def report_returns(data, forecasts, per_seed, config):
    out = config.output_dir
    export(evaluation.accuracy_table(data, forecasts), out, "table_accuracy")
    export(evaluation.seed_table(data, per_seed, config.seeds), out,
           "table_seeds")
    export(evaluation.overnight_table(data, forecasts), out,
           "table_overnight_vs_intraday")
    export(evaluation.economic_table(data, forecasts).set_index("model"),
           out, "table_economic")
    errors = evaluation.price_errors(data, forecasts)
    losses = {"SE": {m: e ** 2 for m, e in errors.items()},
              "AE": {m: abs(e) for m, e in errors.items()}}
    for label, loss in losses.items():
        export(evaluation.pairwise_dm(loss), out,
               f"table_dm_pairwise_{label}")
        export(evaluation.confidence_set(
            loss, 7, config.mcs_replications, config.seed), out,
            f"table_mcs_{label}")
    pd.DataFrame(forecasts, index=data.test_index).assign(
        actual=data.returns[data.validation_end:]).to_csv(
            out / "test_forecasts.csv")
    figures.plot_data(data, out)
    figures.plot_forecasts(data, forecasts, out)
    figures.plot_wealth(data, forecasts, out)


def report_volatility(result, config):
    out = config.output_dir
    actual = result.actual.values
    export(evaluation.volatility_table(actual, result.forecasts), out,
           "table_volatility")
    qlike, squared = evaluation.volatility_losses(actual, result.forecasts)
    for label, loss in [("QLIKE", qlike), ("MSE", squared)]:
        export(evaluation.pairwise_dm(loss), out,
               f"table_dm_pairwise_volatility_{label}")
    export(evaluation.confidence_set(
        qlike, 5, config.mcs_replications, config.seed), out,
        "table_mcs_volatility")
    for name, coefficients in result.har_coefficients.items():
        coefficients.to_csv(out / f"coef_{name}.csv")
    for name, summary in result.summaries.items():
        (out / f"daily_{name.lower()}_summary.txt").write_text(
            str(summary.summary()))
    pd.DataFrame(result.forecasts, index=result.actual.index).assign(
        actual=actual).to_csv(out / "volatility_forecasts.csv")
    figures.plot_volatility(result, out)


def run_information(data, config):
    versions = {}
    for package in ["numpy", "pandas", "scipy", "torch", "yfinance",
                    "statsmodels", "arch", "lightgbm", "scikit-learn",
                    "matplotlib", "chronos-forecasting", "timesfm"]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"quick": config.quick, "seed": config.seed,
            "seeds": config.seeds, "device": config.device,
            "python": platform.python_version(),
            "data_id": data.fingerprint, "versions": versions}


def main():
    config = parse_arguments()
    # LightGBM 4.7 deprecates ``eval_set``; the pinned version supports it.
    warnings.filterwarnings("ignore", message=".*eval_set.*")
    warnings.filterwarnings("ignore", message="adfuller currently returns")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    set_seed(config.seed)
    (config.output_dir / "cache").mkdir(parents=True, exist_ok=True)
    out = config.output_dir

    data = load_dataset(config)
    n = len(data.features)
    LOG.info("n=%d  train/val/test=%d/%d/%d  data_id=%s", n, data.train_end,
             data.validation_end - data.train_end, n - data.validation_end,
             data.fingerprint)
    index = data.features.index
    bounds = [(0, data.train_end), (data.train_end, data.validation_end),
              (data.validation_end, n)]
    split = pd.DataFrame(
        [{"from": index[a], "to": index[b - 1], "n": b - a,
          "days": index[a:b].normalize().nunique()} for a, b in bounds],
        index=["train", "validation", "test"])
    export(split, out, "table_split")
    export(evaluation.stationarity_table(data), out, "table_adf")

    forecasts, per_seed, chosen, summaries = forecast_returns(data, config)
    for name, text in summaries.items():
        (out / f"{name}_summary.txt").write_text(text)
    report_returns(data, forecasts, per_seed, config)

    volatility = volatility_forecasts(data, config)
    report_volatility(volatility, config)
    chosen.update(volatility.chosen)
    (out / "chosen_hyperparameters.json").write_text(
        json.dumps(chosen, indent=2))
    (out / "run_info.json").write_text(
        json.dumps(run_information(data, config), indent=2))
    LOG.info("results: %s", out)


if __name__ == "__main__":
    main()
