"""
Data preparation for: "Study of the Change in Market Capitalization and Stock Prices
Over Time Using Machine Learning Models" (EGX, 2012-2022)

- Loads the 13-company EGX panel (8 industrial + 5 real-estate)
- Builds the 28-variable explanatory feature set (21 daily/technical + 7 near-static
  fundamental ratios), matching the structure of the original study
- Detects & documents price anomalies via rolling z-score (data-quality step)
- Builds two targets: Close price and Market_Cap_Daily
- Chronological 68.2% / 13.6% / 18.2% train/val/test split (matches original thesis)
- Saves one clean, model-ready pickle per company
"""
import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings("ignore")

RAW_PATH = os.environ.get("EGX_INPUT_PATH", "EGX.xlsx")
OUT_DIR = "data"
COMPANIES = ['ABUK','AMOC','EAST','ESRS','JUFO','ORWE','SKPC','SWDY','HELI','MNHD','ORHD','PHDC','TMGH']

# 28 explanatory variables: 21 "daily/technical" (used by all models incl. sequence
# models) + 7 near-static fundamental ratios (added only for tree-based models / XGBoost
# feature matrix, exactly as in the original thesis's LSTM-vs-XGBoost feature split).
TECH_VARS_21 = [
    'Open', 'High', 'Low', 'Log_Volume', 'Daily_Return',
    'MA20', 'MA50', 'RSI_14', 'MACD', 'MACD_Signal', 'MACD_Hist',
    'OBV', 'BB_Upper', 'BB_Mid', 'BB_Lower', 'BB_Width',
    'USD_EGP_Close', 'EGX30_Close', 'CBE_Rate_Pct', 'Inflation_Rate_Pct', 'GDP_Growth_Pct'
]
FUND_VARS_7 = ['DE_Ratio', 'Current_Ratio', 'ROA', 'ROE', 'Net_Margin_Pct', 'Tobins_Q', 'Firm_Size_Log']
ALL_28 = TECH_VARS_21 + FUND_VARS_7

HORIZONS = {'daily': 1, 'weekly': 5, 'monthly': 21}


def detect_and_correct_anomalies(g, col='Close', z_thresh=8.0):
    """Detect single-day price spikes reversed the next day (data errors) via a
    rolling z-score of log returns, then correct by linear interpolation.
    Returns corrected series + a log of corrected dates."""
    s = g[col].copy()
    logret = np.log(s / s.shift(1))
    roll_mean = logret.rolling(21, min_periods=10).mean()
    roll_std = logret.rolling(21, min_periods=10).std()
    z = (logret - roll_mean) / roll_std.replace(0, np.nan)

    corrected_idx = []
    n = len(s)
    for i in range(1, n - 1):
        if pd.isna(z.iloc[i]):
            continue
        # spike then (near) full reversal next day = likely data error, not a real move
        if abs(z.iloc[i]) > z_thresh:
            fwd_ret = np.log(s.iloc[i + 1] / s.iloc[i])
            if np.sign(fwd_ret) == -np.sign(logret.iloc[i]) and abs(fwd_ret) > 0.5 * abs(logret.iloc[i]):
                corrected_idx.append(i)

    s_corrected = s.copy()
    for i in corrected_idx:
        s_corrected.iloc[i] = np.nan
    s_corrected = s_corrected.interpolate(method='linear')
    return s_corrected, corrected_idx


def build_features(df):
    """Ensure engineered columns exist / are consistent (Log_Volume, BB_Width)."""
    df = df.copy()
    if 'Log_Volume' not in df.columns or df['Log_Volume'].isna().all():
        df['Log_Volume'] = np.log1p(df['Volume'])
    if 'BB_Width' not in df.columns or df['BB_Width'].isna().all():
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Mid']
    return df


def main():
    print(f"Loading raw data from: {RAW_PATH}")
    df = pd.read_excel(RAW_PATH, sheet_name="Data")
    raw = df[df["Ticker"].isin(COMPANIES)].copy()
    raw = raw.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    raw = build_features(raw)
    os.makedirs(OUT_DIR, exist_ok=True)
    raw.to_pickle(f"{OUT_DIR}/raw_13companies.pkl")

    anomaly_log = {}
    all_processed = []

    for tkr in COMPANIES:
        g = raw[raw['Ticker'] == tkr].sort_values('Date').reset_index(drop=True)

        # --- Data quality: anomaly detection & correction on Close, then propagate
        # the correction ratio to Market_Cap_Daily (since MCap = Close * shares,
        # and shares are ~fixed day-to-day) ---
        corrected_close, idx = detect_and_correct_anomalies(g, 'Close', z_thresh=8.0)
        if len(idx) > 0:
            ratio = corrected_close / g['Close'].replace(0, np.nan)
            g['Market_Cap_Daily'] = g['Market_Cap_Daily'] * ratio
            anomaly_log[tkr] = {
                'n_corrected': len(idx),
                'dates': g.loc[idx, 'Date'].dt.strftime('%Y-%m-%d').tolist(),
                'orig_close': g.loc[idx, 'Close'].round(4).tolist(),
            }
        g['Close'] = corrected_close
        g['Log_Close'] = np.log(g['Close'])
        g['Log_Market_Cap_Daily'] = np.log(g['Market_Cap_Daily'])

        # --- Fundamental ratios: forward-fill from fiscal-year reference, then
        # back-fill any leading gap (rare, start-of-sample only) ---
        for c in FUND_VARS_7:
            g[c] = g[c].ffill().bfill()

        # --- Targets: h-step-ahead LOG RETURNS for price and market cap, for the
        # three horizons (this IS the daily/weekly/monthly operational definition,
        # Section 1.5 procedural-definitions style: h=1/5/21 trading days) ---
        for name, h in HORIZONS.items():
            g[f'y_price_{name}'] = np.log(g['Close'].shift(-h) / g['Close'])
            g[f'y_mcap_{name}'] = np.log(g['Market_Cap_Daily'].shift(-h) / g['Market_Cap_Daily'])

        g['Ticker'] = tkr
        all_processed.append(g)

    full = pd.concat(all_processed, ignore_index=True)

    # Drop rows with any NaN in the 21 technical vars (early rolling-window warm-up)
    full = full.dropna(subset=TECH_VARS_21).reset_index(drop=True)

    # Save per-company processed frames + chronological split indices (68.2/13.6/18.2%)
    split_info = {}
    for tkr in COMPANIES:
        g = full[full['Ticker'] == tkr].sort_values('Date').reset_index(drop=True)
        n = len(g)
        n_train = int(round(n * 0.682))
        n_val = int(round(n * 0.136))
        g['split'] = 'test'
        g.loc[:n_train - 1, 'split'] = 'train'
        g.loc[n_train:n_train + n_val - 1, 'split'] = 'val'
        g.to_pickle(f"{OUT_DIR}/proc_{tkr}.pkl")
        split_info[tkr] = {
            'n_total': n, 'n_train': n_train, 'n_val': n_val, 'n_test': n - n_train - n_val,
            'date_min': str(g['Date'].min().date()), 'date_max': str(g['Date'].max().date()),
            'train_end': str(g.loc[n_train - 1, 'Date'].date()),
            'val_end': str(g.loc[n_train + n_val - 1, 'Date'].date()),
        }

    with open(f"{OUT_DIR}/anomaly_log.json", "w", encoding="utf-8") as f:
        json.dump(anomaly_log, f, ensure_ascii=False, indent=2)
    with open(f"{OUT_DIR}/split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)
    with open(f"{OUT_DIR}/feature_config.json", "w", encoding="utf-8") as f:
        json.dump({'tech_vars_21': TECH_VARS_21, 'fund_vars_7': FUND_VARS_7,
                    'all_28': ALL_28, 'horizons': HORIZONS}, f, ensure_ascii=False, indent=2)

    print("DONE. Companies processed:", len(COMPANIES))
    print("Anomalies found in:", list(anomaly_log.keys()))
    for k, v in anomaly_log.items():
        print(f"  {k}: {v['n_corrected']} correction(s) on {v['dates']}")
    print("\nSplit sizes (first 3 companies):")
    for tkr in COMPANIES[:3]:
        print(f"  {tkr}: {split_info[tkr]}")


if __name__ == "__main__":
    main()
