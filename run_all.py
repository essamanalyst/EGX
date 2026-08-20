"""
Runs the full study end to end:
  1. prepare_data.py      -> data/proc_<TICKER>.pkl (feature engineering, splits)
  2. run_pipeline.py      -> results/results_long.csv (all 468 model x company x
                              horizon x target results; RW/ARIMA/XGBoost/LSTM/TFT/Hybrid)
  3. stats_tests.py       -> results/dm_test_results.json, chow_test_results.json,
                              wilcoxon_results.json
  4. aggregate_results.py -> results/dm_bh_summary.json, final_summary.json,
                              printed summary tables (as reported in Chapter 4)
  5. generate_figures.py  -> figures/*.png

Usage:
    python run_all.py --input /path/to/EGX.xlsx

Each stage is resumable: rerunning the script skips company/target pairs that
already have results on disk (see the --only flag on run_pipeline.py and
stats_tests.py for finer-grained control, e.g. to parallelize across machines).
"""
import argparse
import subprocess
import sys
import os


def run(cmd):
    print(f"\n{'='*70}\n$ {' '.join(cmd)}\n{'='*70}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to the source EGX.xlsx file")
    ap.add_argument("--skip-modeling", action="store_true",
                     help="Skip run_pipeline.py (use existing results/results_long.csv)")
    args = ap.parse_args()

    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Stage 0: point prepare_data.py at the user-supplied input file
    os.environ["EGX_INPUT_PATH"] = args.input

    run([sys.executable, "prepare_data.py"])
    if not args.skip_modeling:
        run([sys.executable, "run_pipeline.py"])
    run([sys.executable, "stats_tests.py", "--stage", "dm"])
    run([sys.executable, "stats_tests.py", "--stage", "chow"])
    run([sys.executable, "stats_tests.py", "--stage", "wilcoxon"])
    run([sys.executable, "aggregate_results.py"])
    run([sys.executable, "generate_figures.py"])

    print("\nDone. See results/final_summary.json and figures/ for output.")
