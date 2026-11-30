"""Ridge regression and gradient boosting on lagged predictors."""

import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .config import EXTERNAL

# Longest rolling window; earlier rows are incomplete.
BURN_IN = 35


def _design_matrix(features, use_external):
    returns = features["r"]
    columns = {f"r_lag{i}": returns.shift(i) for i in range(1, 15)}
    columns["vol7"] = returns.shift(1).rolling(7).std()
    columns["vol35"] = returns.shift(1).rolling(35).std()
    columns["logvol_lag1"] = features["logvol"].shift(1)
    # Calendar terms are known at the forecast origin and need no lag.
    columns["first_bar"] = features["first_bar"]
    columns["hour"] = features["hour"]
    if use_external:
        for name in EXTERNAL:
            for lag in (1, 2):
                column = f"x_{name}"
                columns[f"{column}_lag{lag}"] = features[column].shift(lag)
    return pd.DataFrame(columns)


def machine_learning_forecasts(data, config):
    """Fit Ridge and LightGBM with and without external predictors.

    Returns:
        Forecast dictionary and selected hyperparameters.
    """
    forecasts, chosen = {}, {}
    a, b = data.train_end, data.validation_end
    mean, std = data.returns[:a].mean(), data.returns[:a].std()
    target = (data.returns - mean) / std
    train, valid = slice(BURN_IN, a), slice(a, b)
    for use_external, suffix in [(False, ""), (True, "-X")]:
        design = _design_matrix(data.features, use_external)
        scaler = StandardScaler().fit(design.iloc[train])
        x = scaler.transform(design.fillna(0))

        candidates = []
        for alpha in np.logspace(-2, 5, 15):
            model = Ridge(alpha=alpha).fit(x[train], target[train])
            loss = np.mean((model.predict(x[valid]) - target[valid]) ** 2)
            candidates.append((loss, alpha, model))
        _, alpha, model = min(candidates, key=lambda c: c[0])
        forecasts["Ridge" + suffix] = model.predict(x[b:]) * std + mean
        chosen["Ridge" + suffix] = {"alpha": float(alpha)}

        candidates = []
        for leaves, rate in itertools.product([7, 15, 31], [0.01, 0.05]):
            # Strong leaf-size and subsampling limits: low signal-to-noise.
            model = lgb.LGBMRegressor(
                n_estimators=2000, num_leaves=leaves, learning_rate=rate,
                min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=config.seed, verbose=-1)
            model.fit(x[train], target[train],
                      eval_set=[(x[valid], target[valid])], eval_metric="l2",
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            loss = model.best_score_["valid_0"]["l2"]
            candidates.append((loss, leaves, rate, model))
        _, leaves, rate, model = min(candidates, key=lambda c: c[0])
        forecasts["LightGBM" + suffix] = model.predict(x[b:]) * std + mean
        chosen["LightGBM" + suffix] = {
            "num_leaves": leaves, "lr": rate,
            "trees": int(model.best_iteration_)}
    return forecasts, chosen
