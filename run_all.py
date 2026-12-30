"""One command for the experiments, the main tables and the figures of the paper.

    python run_all.py            # full run (a GPU is strongly recommended)
    python run_all.py --smoke    # short end-to-end check: 30 origins per series, 3 Optuna trials

Set STOCK_ROOT to choose where data/, results/ and figures/ are written (default: this folder). Finished
outputs are detected and skipped, so an interrupted run continues with the same command; with the saved
forecasts of this package in place, only the data download, the tables and the figures are run.

Stages: environment record -> data -> cpu (random walk, ARIMA, Prophet) -> gpu (Optuna, LSTM, PatchTST,
exogenous-feature LSTMs) -> cadence (retraining at every origin) -> latency -> robustness (tuned PatchTST,
repeated seeds) -> tables (analysis, reviewer_analysis) -> figures.
The scripts in extra/ (effect sizes, Gate 3 tables, power, additional baselines, log-return tests, Box 1)
are separate: python -m extra.run_extra
"""
import subprocess
import sys

from src import config as C

SMOKE = "--smoke" in sys.argv
P = C.paths(smoke=SMOKE)
# (module and arguments, output that marks a finished stage, also part of --smoke)
STAGES = [
    (["src.runner", "env"], P["metadata"] / "environment_metadata.json", True),
    (["src.runner", "data"], None, True),
    (["src.runner", "cpu"], None, True),
    (["src.runner", "gpu"], None, True),
    (["src.runner", "cadence"], None, True),
    (["src.runner", "latency"], P["metrics"] / "latency_raw.csv", True),
    (["src.robustness_runs", "queue"], None, False),
    (["src.analysis"], None, True),
    (["src.reviewer_analysis"], None, False),
    (["src.visualization"], None, True),
]

if __name__ == "__main__":
    for args, done, in_smoke in STAGES:
        if (SMOKE and not in_smoke) or (done and done.exists()):
            print("-- skipped:", " ".join(args), flush=True)
            continue
        cmd = [sys.executable, "-m", *args, *(["--smoke"] if SMOKE else [])]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
