"""
Generates the figures used in the thesis (Chapter 4) from results_long.csv,
hyperparams.json, and dm_bh_summary.json. Run after run_pipeline.py and
stats_tests.py have completed.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
FIG_DIR = "figures"


def fig_mape_by_model():
    df = pd.read_csv(f"{RESULTS_DIR}/results_long.csv")
    sub = df[(df.horizon == "daily") & (df.target == "price")]
    order = ["RW", "TFT", "XGBoost", "Hybrid", "LSTM", "ARIMA"]
    means = sub.groupby("model")["mape"].mean().reindex(order)
    colors = ["#2E7D32", "#7B1FA2", "#1565C0", "#EF6C00", "#6A1B9A", "#C62828"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(len(order)), means.values, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Mean MAPE (%)")
    ax.set_title("Mean MAPE by Model (Daily Horizon, Price Target, Test Set)")
    for i, v in enumerate(means.values):
        ax.text(i, v + 0.05, f"{v:.2f}%", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig_mape_by_model_daily_price.png", dpi=150)
    plt.close()


def fig_mape_by_horizon():
    df = pd.read_csv(f"{RESULTS_DIR}/results_long.csv")
    sub = df[df.target == "price"]
    order = ["RW", "TFT", "XGBoost", "Hybrid", "LSTM", "ARIMA"]
    horizons = ["daily", "weekly", "monthly"]
    pv = sub.pivot_table(index="model", columns="horizon", values="mape", aggfunc="mean").reindex(order)[horizons]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = np.arange(len(horizons))
    width = 0.13
    colors = ["#2E7D32", "#7B1FA2", "#1565C0", "#EF6C00", "#6A1B9A", "#C62828"]
    for i, model in enumerate(order):
        ax.bar(x + i * width - 2.5 * width, pv.loc[model].values, width, label=model, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(["Daily (h=1)", "Weekly (h=5)", "Monthly (h=21)"])
    ax.set_ylabel("Mean MAPE (%)")
    ax.set_title("Forecast Accuracy Across Horizons (Price, Test Set)")
    ax.legend(ncol=3, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig_mape_by_horizon.png", dpi=150)
    plt.close()


def fig_tft_variable_importance():
    with open(f"{RESULTS_DIR}/hyperparams.json") as f:
        hp = json.load(f)
    from collections import defaultdict
    agg = defaultdict(list)
    for v in hp.values():
        if "tft_var_weights" in v:
            for var, w in v["tft_var_weights"].items():
                agg[var].append(w)
    means = {k: np.mean(v) for k, v in agg.items()}
    top = sorted(means.items(), key=lambda x: -x[1])[:10]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    names = [t[0] for t in top][::-1]
    vals = [t[1] * 100 for t in top][::-1]
    ax.barh(names, vals, color="#00695C")
    ax.set_xlabel("Mean Variable-Selection Weight (%)")
    ax.set_title("TFT Native Interpretability: Top 10 Variables")
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig_tft_variable_importance.png", dpi=150)
    plt.close()


def fig_price_mcap_correlation():
    df_raw = pd.read_pickle("data/raw_13companies.pkl")
    companies = ['ABUK','AMOC','EAST','ESRS','JUFO','ORWE','SKPC','SWDY','HELI','MNHD','ORHD','PHDC','TMGH']
    corrs = {t: df_raw[df_raw.Ticker == t]["Close"].corr(df_raw[df_raw.Ticker == t]["Market_Cap_Daily"]) for t in companies}
    corrs = dict(sorted(corrs.items(), key=lambda x: x[1]))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = ["#C62828" if v < 0.85 else "#1565C0" for v in corrs.values()]
    ax.bar(list(corrs.keys()), list(corrs.values()), color=colors)
    ax.axhline(np.mean(list(corrs.values())), color="gray", linestyle="--", linewidth=1,
               label=f"Mean = {np.mean(list(corrs.values())):.3f}")
    ax.set_ylabel("Correlation: Close Price vs. Market Cap")
    ax.set_title("Price-Market Capitalization Correlation by Company (2012-2022)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig_price_mcap_correlation.png", dpi=150)
    plt.close()


def fig_dm_test_summary():
    with open(f"{RESULTS_DIR}/dm_bh_summary.json") as f:
        dm = json.load(f)
    order = ["ARIMA", "LSTM", "XGBoost", "Hybrid", "TFT"]
    vals = [dm[m]["mean_dm"] for m in order]
    sig = [dm[m]["n_sig_bh"] for m in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#C62828" if v > 0 else "#2E7D32" for v in vals]
    ax.bar(order, vals, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Mean Diebold-Mariano Statistic (vs. Random Walk)")
    ax.set_title("DM Test: Model vs. Random-Walk Baseline (13 companies)")
    for i, (v, s) in enumerate(zip(vals, sig)):
        ax.text(i, v + (0.15 if v >= 0 else -0.3), f"{s}/13 sig.", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig_dm_test_summary.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_mape_by_model()
    fig_mape_by_horizon()
    fig_tft_variable_importance()
    fig_price_mcap_correlation()
    fig_dm_test_summary()
    print("All figures generated in", FIG_DIR)
