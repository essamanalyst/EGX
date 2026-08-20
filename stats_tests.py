"""
Statistical apparatus:
1. Diebold-Mariano test (Newey-West HAC, h=1) for the primary daily/price
   scenario: each of {ARIMA, XGBoost, LSTM, TFT, Hybrid} vs RW, per company
   (13 companies x 5 = 65 comparisons, matching the original thesis's scope),
   + Benjamini-Hochberg FDR correction.
2. Chow structural-break test at Nov-2016 and Mar-2020 on the return-generating
   relationship (AR(1)-with-volume specification), per company.
3. Wilcoxon signed-rank tests (paired across the 13 companies) comparing TFT
   to each other model, separately for each of the 6 (horizon x target)
   combinations -- the appropriate lighter-weight rank test for the extended
   multi-horizon / multi-target scope given only company-level summaries are
   economically meaningful there.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests
from models import (make_sequences, fit_predict_rw, fit_predict_arima, fit_predict_xgboost,
                     LSTMMultiHorizon, TemporalFusionTransformerCompact, train_torch_model,
                     train_torch_model_with_search, build_hybrid_features, HORIZON_LIST, LOOKBACK)

DATA_DIR = "data"
RESULTS_DIR = "results"
COMPANIES = ['ABUK','AMOC','EAST','ESRS','JUFO','ORWE','SKPC','SWDY','HELI','MNHD','ORHD','PHDC','TMGH']

with open(f"{DATA_DIR}/feature_config.json") as f:
    FCFG = json.load(f)
TECH21, ALL28 = FCFG['tech_vars_21'], FCFG['all_28']


def dm_test(e1, e2, h=1):
    """Diebold-Mariano test, squared-error loss, Newey-West HAC variance with
    h-1 lags (h=1 here -> simple variance, matching one-step comparison)."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dbar = d.mean()
    # Newey-West with automatic bandwidth ~ h-1 (=0 extra lags for h=1) but we
    # use a small bandwidth (4) for robustness to residual autocorrelation.
    gamma0 = np.var(d, ddof=1)
    L = 4
    var_d = gamma0
    for lag in range(1, L + 1):
        w = 1 - lag / (L + 1)
        cov = np.cov(d[:-lag], d[lag:])[0, 1]
        var_d += 2 * w * cov
    se = np.sqrt(var_d / n)
    dm_stat = dbar / se if se > 0 else 0.0
    pval = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, pval


def zscore_fit(a):
    mu, sd = a.mean(0), a.std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def get_price_daily_predictions(tkr):
    """Refit all 6 models for target=price, horizon=daily (h=1) only, return
    dict model -> (actual_level_test, pred_level_test) aligned arrays."""
    g = pd.read_pickle(f"{DATA_DIR}/proc_{tkr}.pkl")
    level = g['Close'].values.astype(np.float64)
    train_end = (g['split'] == 'train').sum()
    val_end = train_end + (g['split'] == 'val').sum()
    n = len(g)

    X21_raw = g[TECH21].values.astype(np.float64)
    mu21, sd21 = zscore_fit(X21_raw[:train_end])
    X21 = (X21_raw - mu21) / sd21
    X28_raw = g[ALL28].values.astype(np.float64)
    mu28, sd28 = zscore_fit(X28_raw[:train_end])
    X28 = (X28_raw - mu28) / sd28
    y1 = g['y_price_daily'].values.astype(np.float64)

    out = {}
    idxs_all = np.arange(0, n - 1)
    test_mask = g['split'].values[idxs_all] == 'test'
    test_idx = idxs_all[test_mask]

    out['RW'] = (level[test_idx + 1], level[test_idx])

    preds_arima, _ = fit_predict_arima(level[:train_end], level, val_end, test_idx, [1])
    out['ARIMA'] = (level[test_idx + 1], preds_arima[1])

    valid = ~np.isnan(y1)
    Xtr, ytr = X28[:train_end][valid[:train_end]], y1[:train_end][valid[:train_end]]
    Xval, yval = X28[train_end:val_end][valid[train_end:val_end]], y1[train_end:val_end][valid[train_end:val_end]]
    Xtest_idx = np.where((g['split'].values == 'test') & valid)[0]
    pred_ret, _, _ = fit_predict_xgboost(Xtr, ytr, Xval, yval, X28[Xtest_idx])
    out['XGBoost'] = (level[Xtest_idx + 1], level[Xtest_idx] * np.exp(pred_ret))

    y_dict = {h: g[f'y_price_{{1:"daily",5:"weekly",21:"monthly"}}'[h]].values if False else None for h in HORIZON_LIST}
    y_dict = {1: g['y_price_daily'].values.astype(np.float64),
              5: g['y_price_weekly'].values.astype(np.float64),
              21: g['y_price_monthly'].values.astype(np.float64)}
    seqX, seqY, seq_idx = make_sequences(X21, y_dict, LOOKBACK, HORIZON_LIST)
    seq_split = g['split'].values[seq_idx]
    tr_m, va_m, te_m = seq_split == 'train', seq_split == 'val', seq_split == 'test'
    valid_rows = ~np.isnan(seqY).any(axis=1)
    tr_m, va_m, te_m = tr_m & valid_rows, va_m & valid_rows, te_m & valid_rows

    lstm = LSTMMultiHorizon(len(TECH21), 32, 3)
    lstm, _, _ = train_torch_model(lstm, seqX[tr_m], seqY[tr_m], seqX[va_m], seqY[va_m],
                                    max_epochs=40, patience=7, weight_decay=1e-5)
    lstm.eval()
    with torch.no_grad():
        pred_lstm, z_test = lstm(torch.tensor(seqX[te_m], dtype=torch.float32))
        _, z_all = lstm(torch.tensor(seqX, dtype=torch.float32))
    pred_lstm = pred_lstm.numpy(); z_all = z_all.numpy()
    origin = seq_idx[te_m]
    out['LSTM'] = (level[origin + 1], level[origin] * np.exp(pred_lstm[:, 0]))

    def _mk():
        return TemporalFusionTransformerCompact(len(TECH21), 16, 2, 3)
    tft, _, _ = train_torch_model_with_search(_mk, seqX[tr_m], seqY[tr_m], seqX[va_m], seqY[va_m],
                                               lr_grid=(4e-4, 1.5e-4), weight_decay=1e-4,
                                               max_epochs=55, patience=8)
    tft.eval()
    with torch.no_grad():
        pred_tft, _ = tft(torch.tensor(seqX[te_m], dtype=torch.float32))
    pred_tft = pred_tft.numpy()
    out['TFT'] = (level[origin + 1], level[origin] * np.exp(pred_tft[:, 0]))

    z_aligned = np.zeros((n, 2)); z_aligned[seq_idx] = z_all
    has_latent = np.zeros(n, dtype=bool); has_latent[seq_idx] = True
    use = valid & has_latent
    X_hyb = build_hybrid_features(X28, z_aligned)
    tr_sel = use & (g['split'].values == 'train')
    va_sel = use & (g['split'].values == 'val')
    te_idx2 = np.where(use & (g['split'].values == 'test'))[0]
    pred_ret_h, _, _ = fit_predict_xgboost(X_hyb[tr_sel], y1[tr_sel], X_hyb[va_sel], y1[va_sel], X_hyb[te_idx2])
    out['Hybrid'] = (level[te_idx2 + 1], level[te_idx2] * np.exp(pred_ret_h))

    return out


def chow_test(g, break_date):
    """Chow test for structural break in an AR(1)+volume relationship of daily
    returns around `break_date`. Returns (F-stat, p-value, n1, n2)."""
    d = g[['Date', 'Daily_Return', 'Log_Volume']].dropna().reset_index(drop=True)
    d['lag_return'] = d['Daily_Return'].shift(1)
    d = d.dropna().reset_index(drop=True)
    d['const'] = 1.0
    X = d[['const', 'lag_return', 'Log_Volume']].values
    y = d['Daily_Return'].values
    mask1 = d['Date'] < pd.Timestamp(break_date)
    X1, y1_, X2, y2_ = X[mask1], y[mask1], X[~mask1], y[~mask1]
    if len(X1) < 10 or len(X2) < 10:
        return None
    def rss(X_, y_):
        beta, res, rank, sv = np.linalg.lstsq(X_, y_, rcond=None)
        resid = y_ - X_ @ beta
        return np.sum(resid ** 2)
    rss_pool = rss(X, y)
    rss1, rss2 = rss(X1, y1_), rss(X2, y2_)
    k = X.shape[1]
    n = len(y)
    num = (rss_pool - (rss1 + rss2)) / k
    den = (rss1 + rss2) / (n - 2 * k)
    F = num / den if den > 0 else np.nan
    pval = 1 - stats.f.cdf(F, k, n - 2 * k)
    return dict(F=float(F), pval=float(pval), n1=int(mask1.sum()), n2=int((~mask1).sum()))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dm", "chow", "wilcoxon"], required=True)
    ap.add_argument("--companies", type=str, default=None)
    args = ap.parse_args()

    if args.stage == "dm":
        out_path = f"{RESULTS_DIR}/dm_test_results.json"
        results = {}
        if os.path.exists(out_path):
            with open(out_path) as f:
                results = json.load(f)
        companies = args.companies.split(",") if args.companies else COMPANIES
        for tkr in companies:
            if tkr in results:
                print(f"SKIP {tkr}"); continue
            preds = get_price_daily_predictions(tkr)
            actual_rw, pred_rw = preds['RW']
            e_rw = actual_rw - pred_rw
            row = {}
            for m in ['ARIMA', 'XGBoost', 'LSTM', 'TFT', 'Hybrid']:
                actual_m, pred_m = preds[m]
                n = min(len(actual_m), len(actual_rw))
                e_m = actual_m[-n:] - pred_m[-n:]
                e_rw_ = e_rw[-n:]
                stat, p = dm_test(e_m, e_rw_)
                row[m] = {'dm_stat': float(stat), 'pval': float(p)}
            results[tkr] = row
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"DONE {tkr}: {row}")

    elif args.stage == "chow":
        out_path = f"{RESULTS_DIR}/chow_test_results.json"
        results = {}
        for tkr in COMPANIES:
            g = pd.read_pickle(f"{DATA_DIR}/proc_{tkr}.pkl")
            r1 = chow_test(g, '2016-11-01')
            r2 = chow_test(g, '2020-03-01')
            results[tkr] = {'nov2016': r1, 'mar2020': r2}
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(json.dumps(results, indent=2))

    elif args.stage == "wilcoxon":
        df = pd.read_csv(f"{RESULTS_DIR}/results_long.csv")
        out = {}
        for target in ['price', 'mcap']:
            for horizon in ['daily', 'weekly', 'monthly']:
                sub = df[(df.target == target) & (df.horizon == horizon)]
                piv = sub.pivot_table(index='ticker', columns='model', values='mape')
                row = {}
                for m in ['RW', 'ARIMA', 'XGBoost', 'LSTM', 'Hybrid']:
                    if m in piv.columns and 'TFT' in piv.columns:
                        stat, p = stats.wilcoxon(piv['TFT'], piv[m])
                        row[m] = {'W': float(stat), 'pval': float(p),
                                   'tft_better_n': int((piv['TFT'] < piv[m]).sum())}
                out[f"{target}_{horizon}"] = row
        with open(f"{RESULTS_DIR}/wilcoxon_results.json", "w") as f:
            json.dump(out, f, indent=2)
        print(json.dumps(out, indent=2))
