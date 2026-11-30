# Hourly return and daily volatility forecasting for TAN

## Run

```bash
pip install -r requirements.txt
python main.py --root TAN_project
```

Google Colab (GPU runtime), after mounting Drive:

```bash
!pip install -r requirements.txt
!python main.py --root /content/drive/MyDrive/TAN_project
```

`--quick` is a smoke test with a reduced search; its numbers are not reportable.
`--skip-foundation` omits Chronos-2 and TimesFM-2.5 and therefore changes the
model confidence sets.

## Data and reproducibility

* `<root>/data/*.csv` is the frozen Yahoo Finance snapshot. It is downloaded
  only when absent. Yahoo serves hourly bars for about the last 730 days, so
  the reported results require the archived files (`data_id` 83aea54f).
* Seeds: Python, NumPy and PyTorch are seeded at the entry point and before
  every network fit (ensemble seeds 0-4). LightGBM and the bootstrap use seed 0.
* Trained network ensembles are cached under a hash of inputs, grid and seeds.
  Caches in `<root>/results_final/cache` are reused; the log then reports
  `cached`. Retraining on different hardware may change the last digits.

## Layout

| Path | Content |
|---|---|
| `main.py` | entry point and export of all outputs |
| `src/config.py` | split, costs, grids, seeds |
| `src/data.py` | loading, causal alignment, split |
| `src/statistical.py` | Naive, Drift, ARIMA, AR-GARCH, AR-EGARCH |
| `src/ml.py` | Ridge and LightGBM, with and without external predictors |
| `src/deep.py` | LSTM, GRU, DLinear, PatchTST |
| `src/foundation.py` | Chronos-2, TimesFM-2.5 |
| `src/volatility.py` | RW, HAR-RV, HAR-X, GARCH, EGARCH, LSTM-vol(-X) |
| `src/evaluation.py` | accuracy, DM, CW, PT, MCS, trading, QLIKE |
| `src/figures.py` | figures (PDF and 300 dpi PNG) |

## Outputs (`<root>/results_unified/`)

Every `table_*` is written as CSV and LaTeX (`booktabs`).

| File | Content |
|---|---|
| `table_split`, `table_adf` | sample split, unit-root tests (training) |
| `table_accuracy` | 17 return models; DM, CW, PT; Holm-adjusted p-values |
| `table_seeds` | network accuracy across seeds |
| `table_overnight_vs_intraday` | first bar of the day versus later bars |
| `table_economic` | long/short performance at 0-10 bps, buy and hold |
| `table_dm_pairwise_*` | all pairwise DM p-values |
| `table_mcs_*` | 90% model confidence set p-values |
| `table_volatility` | seven volatility models; DM versus HAR-RV and RW |
| `*_summary.txt`, `coef_*.csv` | estimated parameters |
| `fig_*` | price/returns, forecasts, wealth, volatility |
| `chosen_hyperparameters.json`, `run_info.json` | settings and versions |

Pairwise p-values are unadjusted; family-wise inference rests on the model
confidence set and the Holm columns.
