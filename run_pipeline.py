"""
Orchestrates the full experiment: for each of 13 companies x 2 targets
(price, market cap), fits RW / ARIMA / XGBoost / LSTM / TFT / Hybrid and
evaluates 1/5/21-day-ahead (daily/weekly/monthly) forecasts on the test set.

Results are appended incrementally to results/results_long.csv so progress can
be monitored and the run is resumable.
"""
import sys, os, json, time, traceback
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import torch
from models import (make_sequences, rmse, mae, mape, r2, fit_predict_rw,
                     fit_predict_arima, fit_predict_xgboost, LSTMMultiHorizon,
                     TemporalFusionTransformerCompact, train_torch_model,
                     train_torch_model_with_search,
                     build_hybrid_features, HORIZON_LIST, LOOKBACK)

DATA_DIR = "data"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

with open(f"{DATA_DIR}/feature_config.json") as f:
    FCFG = json.load(f)
TECH21 = FCFG['tech_vars_21']
FUND7 = FCFG['fund_vars_7']
ALL28 = FCFG['all_28']
HNAME = {1: 'daily', 5: 'weekly', 21: 'monthly'}

COMPANIES = ['ABUK','AMOC','EAST','ESRS','JUFO','ORWE','SKPC','SWDY','HELI','MNHD','ORHD','PHDC','TMGH']
TARGETS = ['price', 'mcap']
RESULTS_CSV = f"{RESULTS_DIR}/results_long.csv"
HP_JSON = f"{RESULTS_DIR}/hyperparams.json"
LOG_PATH = f"{RESULTS_DIR}/run_log.txt"


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def zscore_fit(train_arr):
    mu = train_arr.mean(axis=0)
    sd = train_arr.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def append_results(rows):
    df = pd.DataFrame(rows)
    header = not os.path.exists(RESULTS_CSV)
    df.to_csv(RESULTS_CSV, mode='a', header=header, index=False)


def save_hp(entry):
    hp = {}
    if os.path.exists(HP_JSON):
        with open(HP_JSON) as f:
            hp = json.load(f)
    hp.update(entry)
    with open(HP_JSON, "w") as f:
        json.dump(hp, f, indent=2, default=str)


def process_company_target(tkr, target, fast_mode=False):
    t_start = time.time()
    g = pd.read_pickle(f"{DATA_DIR}/proc_{tkr}.pkl")
    level_col = 'Close' if target == 'price' else 'Market_Cap_Daily'
    ycols = {h: f'y_{target}_{HNAME[h]}' for h in HORIZON_LIST}

    n = len(g)
    train_end = (g['split'] == 'train').sum()
    val_end = train_end + (g['split'] == 'val').sum()

    # ---- feature matrices ----
    X21_raw = g[TECH21].values.astype(np.float64)
    X28_raw = g[ALL28].values.astype(np.float64)
    level = g[level_col].values.astype(np.float64)

    mu21, sd21 = zscore_fit(X21_raw[:train_end])
    X21 = (X21_raw - mu21) / sd21
    mu28, sd28 = zscore_fit(X28_raw[:train_end])
    X28 = (X28_raw - mu28) / sd28

    y_dict = {h: g[ycols[h]].values.astype(np.float64) for h in HORIZON_LIST}

    rows_out = []
    hp_entry = {}

    # ================= RW =================
    idxs_all = np.arange(0, n - max(HORIZON_LIST))
    origin_level = level[idxs_all]
    test_mask = g['split'].values[idxs_all] == 'test'
    for h in HORIZON_LIST:
        target_level = level[idxs_all + h]
        pred_level = origin_level  # RW: no change
        it = test_mask
        rows_out.append(dict(ticker=tkr, target=target, horizon=HNAME[h], model='RW',
                              rmse=rmse(target_level[it], pred_level[it]),
                              mae=mae(target_level[it], pred_level[it]),
                              mape=mape(target_level[it], pred_level[it]),
                              r2=r2(target_level[it], pred_level[it]), n_test=int(it.sum())))

    # ================= ARIMA =================
    try:
        preds_arima, order = fit_predict_arima(level[:train_end], level, val_end, idxs_all[test_mask], HORIZON_LIST)
        for h in HORIZON_LIST:
            target_level = level[idxs_all[test_mask] + h]
            pred_level = preds_arima[h]
            rows_out.append(dict(ticker=tkr, target=target, horizon=HNAME[h], model='ARIMA',
                                  rmse=rmse(target_level, pred_level), mae=mae(target_level, pred_level),
                                  mape=mape(target_level, pred_level), r2=r2(target_level, pred_level),
                                  n_test=len(target_level)))
        hp_entry['arima_order'] = order
    except Exception as e:
        log(f"  ARIMA failed for {tkr}/{target}: {e}")

    # ================= XGBoost (direct, per-horizon) =================
    xgb_hp = {}
    for h in HORIZON_LIST:
        y = y_dict[h]
        valid = ~np.isnan(y)
        Xtr = X28[:train_end][valid[:train_end]]
        ytr = y[:train_end][valid[:train_end]]
        Xval = X28[train_end:val_end][valid[train_end:val_end]]
        yval = y[train_end:val_end][valid[train_end:val_end]]
        Xtest_idx = np.where((g['split'].values == 'test') & valid)[0]
        Xtest = X28[Xtest_idx]
        pred_ret, params, _ = fit_predict_xgboost(Xtr, ytr, Xval, yval, Xtest)
        pred_level = level[Xtest_idx] * np.exp(pred_ret)
        target_level = level[Xtest_idx + h]
        rows_out.append(dict(ticker=tkr, target=target, horizon=HNAME[h], model='XGBoost',
                              rmse=rmse(target_level, pred_level), mae=mae(target_level, pred_level),
                              mape=mape(target_level, pred_level), r2=r2(target_level, pred_level),
                              n_test=len(target_level)))
        xgb_hp[HNAME[h]] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                             for k, v in params.items() if k in ['max_depth', 'learning_rate', 'n_estimators']}
    hp_entry['xgboost'] = xgb_hp

    # ================= sequences for LSTM / TFT =================
    seqX, seqY, seq_idx = make_sequences(X21, y_dict, LOOKBACK, HORIZON_LIST)
    seq_split = g['split'].values[seq_idx]
    tr_m, va_m, te_m = seq_split == 'train', seq_split == 'val', seq_split == 'test'
    valid_rows = ~np.isnan(seqY).any(axis=1)
    tr_m, va_m, te_m = tr_m & valid_rows, va_m & valid_rows, te_m & valid_rows

    max_epochs = 12 if fast_mode else 40
    patience = 4 if fast_mode else 7

    # ---- LSTM ----
    lstm_model = LSTMMultiHorizon(n_features=len(TECH21), hidden=32, n_horizons=len(HORIZON_LIST))
    lstm_model, n_ep, _ = train_torch_model(lstm_model, seqX[tr_m], seqY[tr_m], seqX[va_m], seqY[va_m],
                                             max_epochs=max_epochs, patience=patience, weight_decay=1e-5)
    lstm_model.eval()
    with torch.no_grad():
        pred_test, z_test = lstm_model(torch.tensor(seqX[te_m], dtype=torch.float32))
        pred_test = pred_test.numpy()
        _, z_all = lstm_model(torch.tensor(seqX, dtype=torch.float32))
        z_all = z_all.numpy()
    for hi, h in enumerate(HORIZON_LIST):
        origin_idx = seq_idx[te_m]
        pred_level = level[origin_idx] * np.exp(pred_test[:, hi])
        target_level = level[origin_idx + h]
        rows_out.append(dict(ticker=tkr, target=target, horizon=HNAME[h], model='LSTM',
                              rmse=rmse(target_level, pred_level), mae=mae(target_level, pred_level),
                              mape=mape(target_level, pred_level), r2=r2(target_level, pred_level),
                              n_test=len(target_level)))
    hp_entry['lstm_epochs'] = n_ep

    # ---- TFT (small LR search: 3 candidate learning rates, val-loss selected --
    # matches the tuning rigor given to the tree-based models via random/Bayesian
    # search; TFT's higher parameter count needs this more than the smaller LSTM) ----
    def _mk_tft():
        return TemporalFusionTransformerCompact(n_features=len(TECH21), d_model=16, n_heads=2,
                                                 n_horizons=len(HORIZON_LIST))
    tft_epochs = 8 if fast_mode else 55
    tft_patience = 3 if fast_mode else 8
    tft_model, n_ep_tft, best_lr = train_torch_model_with_search(
        _mk_tft, seqX[tr_m], seqY[tr_m], seqX[va_m], seqY[va_m],
        lr_grid=(4e-4, 1.5e-4),
        weight_decay=1e-4, max_epochs=tft_epochs, patience=tft_patience)
    tft_model.eval()
    with torch.no_grad():
        out_test = tft_model(torch.tensor(seqX[te_m], dtype=torch.float32), return_attn=True)
        pred_test_tft = out_test[0].numpy()
        attn_w_test = out_test[2].numpy()
        var_w_test = out_test[3].numpy()
    for hi, h in enumerate(HORIZON_LIST):
        origin_idx = seq_idx[te_m]
        pred_level = level[origin_idx] * np.exp(pred_test_tft[:, hi])
        target_level = level[origin_idx + h]
        rows_out.append(dict(ticker=tkr, target=target, horizon=HNAME[h], model='TFT',
                              rmse=rmse(target_level, pred_level), mae=mae(target_level, pred_level),
                              mape=mape(target_level, pred_level), r2=r2(target_level, pred_level),
                              n_test=len(target_level)))
    hp_entry['tft_epochs'] = n_ep_tft
    hp_entry['tft_lr'] = best_lr
    # save mean variable-selection weight per feature (interpretability, TFT-native)
    mean_var_w = var_w_test.mean(axis=(0, 1)).tolist()
    hp_entry['tft_var_weights'] = dict(zip(TECH21, [round(float(x), 4) for x in mean_var_w]))
    # attention "recency focus": mean attention weight on last vs. earlier timesteps
    hp_entry['tft_attn_last_step_share'] = float(attn_w_test[:, -1, :].mean())

    # ================= Hybrid (LSTM latents + 28 feats -> XGBoost) =================
    z_aligned = np.zeros((n, 2))
    z_aligned[seq_idx] = z_all
    hybrid_hp = {}
    for h in HORIZON_LIST:
        y = y_dict[h]
        valid = ~np.isnan(y)
        has_latent = np.zeros(n, dtype=bool)
        has_latent[seq_idx] = True
        use = valid & has_latent
        X_hyb_full = build_hybrid_features(X28, z_aligned)
        tr_sel = use & (g['split'].values == 'train')
        va_sel = use & (g['split'].values == 'val')
        te_idx = np.where(use & (g['split'].values == 'test'))[0]
        pred_ret, params, _ = fit_predict_xgboost(X_hyb_full[tr_sel], y[tr_sel],
                                                    X_hyb_full[va_sel], y[va_sel], X_hyb_full[te_idx])
        pred_level = level[te_idx] * np.exp(pred_ret)
        target_level = level[te_idx + h]
        rows_out.append(dict(ticker=tkr, target=target, horizon=HNAME[h], model='Hybrid',
                              rmse=rmse(target_level, pred_level), mae=mae(target_level, pred_level),
                              mape=mape(target_level, pred_level), r2=r2(target_level, pred_level),
                              n_test=len(target_level)))
        hybrid_hp[HNAME[h]] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                for k, v in params.items() if k in ['max_depth', 'learning_rate', 'n_estimators']}
    hp_entry['hybrid'] = hybrid_hp

    append_results(rows_out)
    save_hp({f"{tkr}_{target}": hp_entry})
    elapsed = time.time() - t_start
    log(f"DONE {tkr}/{target} in {elapsed:.1f}s ({len(rows_out)} rows)")
    return elapsed


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", type=str, default=None, help="comma list TICKER:target")
    args = ap.parse_args()

    if os.path.exists(RESULTS_CSV) and args.only is None:
        done = pd.read_csv(RESULTS_CSV)
        done_pairs = set(zip(done['ticker'], done['target']))
    else:
        done_pairs = set()

    tasks = [(t, tg) for t in COMPANIES for tg in TARGETS]
    if args.only:
        want = set()
        for item in args.only.split(","):
            tk, tg = item.split(":")
            want.add((tk, tg))
        tasks = [t for t in tasks if t in want]

    total_time = 0
    for tkr, target in tasks:
        if (tkr, target) in done_pairs:
            log(f"SKIP {tkr}/{target} (already done)")
            continue
        try:
            el = process_company_target(tkr, target, fast_mode=args.fast)
            total_time += el
        except Exception as e:
            log(f"ERROR {tkr}/{target}: {e}\n{traceback.format_exc()}")
    log(f"ALL DONE. total elapsed for this run: {total_time:.1f}s")
