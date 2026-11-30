"""Zero-shot forecasts from pretrained time-series foundation models."""

import numpy as np

from .config import FOUNDATION_CONTEXT


def _contexts(data):
    returns = data.returns
    return np.stack([
        returns[max(0, t - FOUNDATION_CONTEXT):t]
        for t in range(data.validation_end, len(returns))
    ]).astype(np.float32)


def _chronos(contexts, device):
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2",
                                                device_map=device)
    forecasts = []
    for start in range(0, len(contexts), 128):
        quantiles, _ = pipeline.predict_quantiles(
            contexts[start:start + 128][:, None, :], prediction_length=1,
            quantile_levels=[0.5])
        forecasts += [float(q[0, 0, 0]) for q in quantiles]
    return np.array(forecasts)


def _timesfm(contexts):
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch")
    # Returns take both signs, so the positivity constraint is disabled.
    model.compile(timesfm.ForecastConfig(
        max_context=FOUNDATION_CONTEXT, max_horizon=1, normalize_inputs=True,
        infer_is_positive=False, per_core_batch_size=64))
    forecasts = []
    for start in range(0, len(contexts), 64):
        batch = list(contexts[start:start + 64])
        point, _ = model.forecast(horizon=1, inputs=batch)
        forecasts += list(np.asarray(point)[:len(batch), 0])
    return np.array(forecasts)


def foundation_forecasts(data, config):
    """Median one-step forecasts; errors propagate to avoid partial tables."""
    contexts = _contexts(data)
    return {"Chronos-2": _chronos(contexts, config.device),
            "TimesFM-2.5": _timesfm(contexts)}
