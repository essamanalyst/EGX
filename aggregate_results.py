"""
Aggregates results_long.csv (+ hyperparams.json, dm_test_results.json,
chow_test_results.json) into the summary tables reported in Chapter 4 of the
thesis. Run after run_pipeline.py and stats_tests.py (all three stages).
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RESULTS_DIR = "results"


def aggregate_dm_with_bh():
    with open(f"{RESULTS_DIR}/dm_test_results.json") as f:
        dm = json.load(f)
    rows = [(tkr, model, res["dm_stat"], res["pval"])
            for tkr, comps in dm.items() for model, res in comps.items()]
    pvals = [r[3] for r in rows]
    rej, pval_adj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    out = {}
    for (tkr, model, stat, p), padj, rj in zip(rows, pval_adj, rej):
        out.setdefault(model, {"n_sig_raw": 0, "n_sig_bh": 0, "n": 0, "mean_dm": []})
        out[model]["n"] += 1
        out[model]["mean_dm"].append(stat)
        if p < 0.05:
            out[model]["n_sig_raw"] += 1
        if rj:
            out[model]["n_sig_bh"] += 1
    for model in out:
        out[model]["mean_dm"] = float(np.mean(out[model]["mean_dm"]))
    with open(f"{RESULTS_DIR}/dm_bh_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("=== Diebold-Mariano vs RW (BH-corrected) ===")
    print(json.dumps(out, indent=2))
    return out


def main_summary_tables():
    df = pd.read_csv(f"{RESULTS_DIR}/results_long.csv")
    order = ["RW", "ARIMA", "XGBoost", "LSTM", "TFT", "Hybrid"]

    print("\n=== Overall mean MAPE / RMSE / R2 by model ===")
    print(df.groupby("model")[["mae", "mape", "rmse", "r2"]].mean().reindex(order).round(4))

    print("\n=== Mean MAPE by model x horizon ===")
    print(df.pivot_table(index="model", columns="horizon", values="mape", aggfunc="mean")
          .reindex(order)[["daily", "weekly", "monthly"]].round(3))

    print("\n=== Mean MAPE by model x target ===")
    print(df.pivot_table(index="model", columns="target", values="mape", aggfunc="mean").reindex(order).round(3))

    print("\n=== Primary scenario (daily, price): per-company MAPE ===")
    sub = df[(df.horizon == "daily") & (df.target == "price")]
    print(sub.pivot_table(index="ticker", columns="model", values="mape")[order].round(3))

    print("\n=== Sector comparison (Hybrid model) ===")
    industrial = ['ABUK','AMOC','EAST','ESRS','JUFO','ORWE','SKPC','SWDY']
    df["sector"] = df["ticker"].apply(lambda x: "industrial" if x in industrial else "realestate")
    hyb = df[df.model == "Hybrid"]
    ind_mape = hyb[hyb.sector == "industrial"]["mape"]
    re_mape = hyb[hyb.sector == "realestate"]["mape"]
    t, p = stats.ttest_ind(ind_mape, re_mape)
    print(f"industrial mean={ind_mape.mean():.3f}  realestate mean={re_mape.mean():.3f}  t={t:.3f}  p={p:.3f}")

    summary = {
        "overall_mape": df.groupby("model")["mape"].mean().round(3).to_dict(),
        "overall_r2": df.groupby("model")["r2"].mean().round(4).to_dict(),
        "mape_by_horizon": df.pivot_table(index="model", columns="horizon", values="mape", aggfunc="mean").round(3).to_dict(),
        "mape_by_target": df.pivot_table(index="model", columns="target", values="mape", aggfunc="mean").round(3).to_dict(),
    }
    with open(f"{RESULTS_DIR}/final_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


def price_mcap_correlation():
    df = pd.read_pickle("data/raw_13companies.pkl")
    companies = ['ABUK','AMOC','EAST','ESRS','JUFO','ORWE','SKPC','SWDY','HELI','MNHD','ORHD','PHDC','TMGH']
    print("\n=== Price vs Market-Cap correlation by company ===")
    corrs = {}
    for t in companies:
        sub = df[df.Ticker == t]
        corrs[t] = sub["Close"].corr(sub["Market_Cap_Daily"])
    for k, v in sorted(corrs.items(), key=lambda x: x[1]):
        print(f"  {k}: {v:.4f}")
    print(f"  Average: {np.mean(list(corrs.values())):.4f}")


if __name__ == "__main__":
    aggregate_dm_with_bh()
    main_summary_tables()
    price_mcap_correlation()
