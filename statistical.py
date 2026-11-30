"""Random-walk benchmarks, ARIMA and conditional-variance models."""

import itertools
import logging
import warnings

import numpy as np
from arch import arch_model
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

LOG = logging.getLogger(__name__)


def naive_and_drift(data):
    horizon = len(data.returns) - data.validation_end
    drift = data.returns[:data.train_end].mean()
    return {"Naive": np.zeros(horizon), "Drift": np.full(horizon, drift)}


def arima_forecast(data, config):
    """Select ARMA(p, q) for returns by training AIC and filter forward.

    Returns:
        Test forecasts of shape (n_test,), the order for log price, and the
        fitted training model.
    """
    train = data.returns[:data.train_end]
    orders = range(3 if config.quick else 6)
    candidates = []
    for p, q in itertools.product(orders, orders):
        try:
            with warnings.catch_warnings():
                # Convergence is checked below for the selected order only.
                warnings.simplefilter("ignore", ConvergenceWarning)
                fit = ARIMA(train, order=(p, 0, q), trend="c").fit()
        except (ValueError, np.linalg.LinAlgError) as error:
            LOG.warning("ARMA(%d,%d) failed: %s", p, q, error)
            continue
        candidates.append((fit.aic, (p, 1, q), fit))
    _, order, fit = min(candidates, key=lambda c: c[0])
    if not fit.mle_retvals.get("converged", True):
        LOG.warning("selected ARIMA%s did not converge", order)
    filtered = fit.apply(data.returns, refit=False)
    forecast = np.asarray(filtered.fittedvalues)[data.validation_end:]
    return forecast, order, fit


def ar_garch_forecast(data, volatility):
    """Joint AR(p)-(E)GARCH(1,1) with Student-t errors, p chosen by BIC.

    Args:
        data: Dataset.
        volatility: ``"GARCH"`` or ``"EGARCH"``.

    Returns:
        Test forecasts of shape (n_test,) and the fitted result.
    """
    # Percent returns keep the likelihood well scaled.
    scaled = data.returns * 100
    asymmetry = {"o": 1} if volatility == "EGARCH" else {}
    fits = []
    for p in range(1, 6):
        model = arch_model(scaled, mean="AR", lags=p, vol=volatility, p=1,
                           q=1, dist="t", rescale=False, **asymmetry)
        fits.append((model.fit(last_obs=data.train_end, disp="off"), p))
    result, p = min(fits, key=lambda f: f[0].bic)
    if result.convergence_flag != 0:
        LOG.warning("AR-%s did not converge", volatility)
    constant = result.params.iloc[0]
    phi = result.params.iloc[1:1 + p].values
    forecast = np.array([
        constant + phi @ scaled[t - p:t][::-1]
        for t in range(data.validation_end, len(scaled))])
    return forecast / 100, result
