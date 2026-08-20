# Market Capitalization & Stock Price Forecasting on the Egyptian Exchange
### Multi-Horizon Prediction with Temporal Fusion Transformer, ARIMA, XGBoost, LSTM & a Hybrid Model

Code accompanying the thesis *"A Study of the Change in Market Capitalization and
Stock Prices Over Time Using Machine Learning Models"* (EGX, 2012–2022).

This repository reproduces every number, table, and figure in the thesis directly
from the raw EGX daily dataset — nothing is hand-entered. It compares six
forecasting models across **13 EGX-listed companies** (8 industrial + 5
real-estate), **2 targets** (closing price and market capitalization), and
**3 horizons** (daily / weekly / monthly, defined as 1 / 5 / 21 trading-day-ahead
forecasts), for **468 total model×company×horizon×target results**.

## Models

| Model | Type | Notes |
|---|---|---|
| Random Walk (RW) | Naive baseline | Closed-form, no training |
| ARIMA | Classical statistical | Grid-searched (p,d,q), native multi-step forecast |
| XGBoost | Gradient-boosted trees | Direct strategy (one model per horizon), random hyperparameter search |
| LSTM | Recurrent deep learning | Multi-horizon output head, 2-unit bottleneck (latent features feed the hybrid) |
| **TFT** (Temporal Fusion Transformer) | Attention-based deep learning | Variable Selection Networks, Gated Residual Networks, interpretable multi-head attention, native multi-horizon output |
| Hybrid | Stacked ensemble | LSTM latent features + 28 raw features → XGBoost |

## Repository layout

```
prepare_data.py       # Load EGX.xlsx, engineer 28 features, quality checks, train/val/test split
models.py              # All 6 model implementations (RW, ARIMA, XGBoost, LSTM, TFT, Hybrid)
run_pipeline.py         # Orchestrates training + evaluation for all 13 companies x 2 targets
stats_tests.py           # Diebold-Mariano, Chow structural-break, Wilcoxon signed-rank tests
aggregate_results.py      # Produces the summary tables reported in the thesis
generate_figures.py        # Produces the 5 figures reported in the thesis
run_all.py                  # Runs the full pipeline end-to-end
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python run_all.py --input /path/to/EGX.xlsx
```

This will populate `data/`, `results/`, and `figures/` with everything needed to
reproduce the thesis's Chapter 4 tables and figures. On a single CPU core (no
GPU), the full run (6 models × 13 companies × 2 targets) takes approximately
45–55 minutes; see the "computational cost" note in `run_pipeline.py`'s
module docstring and Section 3.14 of the thesis for a per-model breakdown.

### Running stages individually

Each stage is independently resumable (safe to re-run; already-completed
company/target pairs are skipped automatically):

```bash
python prepare_data.py
python run_pipeline.py                    # or: --only ABUK:price,ABUK:mcap
python stats_tests.py --stage dm
python stats_tests.py --stage chow
python stats_tests.py --stage wilcoxon
python aggregate_results.py
python generate_figures.py
```

## Data requirements

`EGX.xlsx` must contain a `Data` sheet with (at minimum) these columns:
`Ticker, Date, Open, High, Low, Close, Volume, Market_Cap_Daily`, plus the
technical/macro/fundamental columns listed in `prepare_data.py`'s
`TECH_VARS_21` and `FUND_VARS_7`. See `prepare_data.py` for the full column
list and the exact 28-variable feature construction.

## Key design decisions (see thesis Chapter 3 for full rationale)

- **Multi-horizon definition**: horizons are defined by *trading steps ahead*
  (h=1/5/21) on the full daily-frequency dataset, not by resampling to
  weekly/monthly data frequency — this preserves enough training data for the
  deep-learning models while still answering "how does accuracy change with
  forecast horizon."
- **Two targets modeled explicitly**: price and market cap are forecast in
  parallel (not treated as interchangeable), since their correlation varies
  materially by company (0.56–1.00; see the correlation table produced by
  `aggregate_results.py`).
- **TFT training required specific stabilization**: an early training attempt
  with a naive learning rate produced severe overfitting, and a subsequent
  attempt suffered a convergence-collapse pathology (near-constant, nonsensical
  predictions) traced to output-layer weight initialization. Both issues and
  their fixes are implemented directly in `models.py`
  (`train_torch_model_with_search`, `TemporalFusionTransformerCompact._init_output_layers`)
  and documented in Section 3.11 of the thesis — this is not hidden or
  glossed over, since honest documentation of what did and didn't work is
  part of the point.

## License

Provided for academic and research use accompanying the thesis above.
