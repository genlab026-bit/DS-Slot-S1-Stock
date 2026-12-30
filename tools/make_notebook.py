"""Build notebooks/S1_Stock_Forecasting_Pipeline.ipynb from the project sources.

    python tools/make_notebook.py

The notebook embeds src/ and tests/, so it runs on Colab or Kaggle without the repository. Run this script after
any change in src/ or tests/ to keep the two identical.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "S1_Stock_Forecasting_Pipeline.ipynb"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, hidden=False):
    meta = {"collapsed": True, "jupyter": {"source_hidden": True}} if hidden else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


def module(path, title, text):
    md(f"#### `{path}`: {title}\n\n{text}")
    code(f"%%writefile {{CODE}}/{path}\n" + (ROOT / path).read_text(encoding="utf8"), hidden=True)


md("""
# Can Deep Learning Beat a Random Walk?
### A Walk-Forward, Directional, and Cost-Aware Evaluation of ARIMA, LSTM, and PatchTST

This notebook is the pipeline of the paper, from the data download to the main tables and figures. Section, table and figure numbers are those of the paper; numbers starting with S or a letter are in the Supplementary Material.

| Part | Content | Paper |
|---|---|---|
| **1. Setup** | settings, platform, packages | 3.9 |
| **2. Source code** | the modules of `src/`, one cell each | 3.1-3.8 |
| **3. Unit tests** | leakage, forecast alignment, statistical tests, backtest | 3.9 |
| **4. Data** | Yahoo Finance download and eligibility checks | 3.1 |
| **5. Experiments** | ARIMA, LSTM, PatchTST, Prophet, exogenous features, retraining cadence, latency | 4.1-4.8 |
| **6. Tables and figures** | computed from the saved forecasts | all |
| **7. Results** | shown in the order of the paper | 4.1-4.9, App. C |
| **8. Validation** | independent recalculation of the reported numbers | |
| **9. Not in this notebook** | analyses that are separate scripts | |

**Design.** Ten US large caps, daily adjusted closes 2011-2025, expanding-window walk-forward forecasts in two test windows: primary (last 20 percent of each series, 2023-2025) and secondary (2018-2020). Horizons 1, 5 and 21 days. Seed 42.

**Two retraining schedules.** In the *Headline Protocol* the LSTM and PatchTST are retrained at every forecast origin. In the *Computational-Budget Sensitivity Protocol* they are retrained every 63 test days; here it is used for the exogenous-feature LSTMs and as the comparison arm of the cadence study.

The backtest is an offline historical simulation. Nothing here connects to a broker or places orders.
""")

# ------------------------------------------------------------------ 1
md("""
## 1. Setup

### 1.1 Settings

- `RUN_TRAINING = False` (default) uses saved forecasts: put the `results` folder and `data/metadata` of the repository into the project folder first (`MyDrive/stock_forecasting_research/` on Colab). Tests, tables, figures and validation then run in minutes.
- `RUN_TRAINING = True` runs every experiment. Finished outputs are skipped, so after a disconnect run the notebook again and it continues. Retraining at every origin is by far the longest part: in the recorded runs, one one-day series took 1.4-3.6 hours for the LSTM and 6.6-9.5 hours for PatchTST, and there are 80 series.
""")
code("""
RUN_TRAINING = False      # True: run the experiments of Part 5; False: use saved forecasts
PROJECT = 'stock_forecasting_research'
""")
md("### 1.2 Platform and folders\n\nWorks on Google Colab and on Kaggle. Choose a GPU runtime when `RUN_TRAINING = True`.")
code("""
import glob, os, shutil, sys

ON_KAGGLE = os.path.exists('/kaggle/working')
if ON_KAGGLE:
    ROOT, CODE = f'/kaggle/working/{PROJECT}', '/kaggle/working/code'
    os.makedirs(ROOT, exist_ok=True)
    for prev in glob.glob(f'/kaggle/input/**/{PROJECT}', recursive=True)[:1]:    # saved results attached as a dataset
        shutil.copytree(prev, ROOT, dirs_exist_ok=True)
        print('copied saved results from', prev)
else:
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT, CODE = f'/content/drive/MyDrive/{PROJECT}', '/content/code'

for d in ('src', 'tests', 'tools'):
    os.makedirs(f'{CODE}/{d}', exist_ok=True)
for d in ('src', 'tests'):
    open(f'{CODE}/{d}/__init__.py', 'w').close()
os.makedirs(f'{ROOT}/results/logs', exist_ok=True)
os.environ.update(STOCK_ROOT=ROOT, PYTHONPATH=CODE, PYTHONWARNINGS='ignore')
sys.path.insert(0, CODE)
os.chdir(CODE)

n_saved = len(glob.glob(f'{ROOT}/results/predictions/*/*.parquet'))
print('platform:', 'Kaggle' if ON_KAGGLE else 'Colab', '| project folder:', ROOT, '| saved forecast files:', n_saved)
if not RUN_TRAINING and n_saved == 0:
    raise SystemExit('No saved forecasts found: copy the results folder of the repository into ' + ROOT
                     + ', or set RUN_TRAINING = True.')
""")
md("### 1.3 Packages\n\nVersions of the reported run that Colab does not pin itself. The full list is in `requirements_lock.txt`.")
code("""
!pip -q install pmdarima==2.1.1 prophet==1.5.0 optuna==5.1.0 yfinance==0.2.66
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no GPU: training would run on the CPU and be much slower"
""")

# ------------------------------------------------------------------ 2
md("## 2. Source code\n\nEach cell writes one module to the code folder. The files are identical to `src/` in the repository.")
GROUPS = [
    ("2.1 Configuration and data (Sections 3.1, 3.2, 3.6)", [
        ("config", "settings", "Tickers, dates, search spaces, training rules, backtest costs and output folders."),
        ("data_collection", "download and checks", "Yahoo Finance download (adjusted close), cleaning without interpolation, eligibility rules and the retrieval record."),
        ("preprocessing", "splits and model inputs", "Chronological splits of both test windows, training-only scaling, purged training and validation anchors."),
        ("volatility_regimes", "calm and turbulent days", "Labels known at the forecast origin, with the training-window median as threshold.")]),
    ("2.2 Metrics and statistical tests (Sections 3.4, 3.5, 3.7)", [
        ("evaluation", "error and direction metrics", "RMSE, MAE, MAPE, nRMSE, MASE and directional accuracy."),
        ("statistical_tests", "tests", "Pesaran-Timmermann, Diebold-Mariano with the HLN correction and Newey-West variance, Clark-West, Holm.")]),
    ("2.3 Models (Section 3.3, Appendix C)", [
        ("arima_model", "auto-ARIMA", "Order selected once on the initial training window, coefficients updated at every origin."),
        ("nn_training", "training loop", "Shared by both networks: Adam, squared error, early stopping, best weights restored."),
        ("lstm_model", "LSTM", "One to three layers, per-ticker configuration from the Bayesian search."),
        ("patchtst_model", "PatchTST", "Hugging Face `transformers` implementation."),
        ("hyperparameter_optimization", "tuning", "Optuna search for the LSTM (25 trials) and patch length for PatchTST."),
        ("prophet_model", "Prophet", "Reported in Appendix C only; refitted every 5 test days.")]),
    ("2.4 Walk-forward engine and stage runner (Section 3.4)", [
        ("walk_forward", "walk-forward forecasts", "Random-walk benchmarks, neural walk-forward with leakage assertions, forecast records."),
        ("benchmarking", "environment and latency", "Hardware and software record, latency benchmark (Section 4.8)."),
        ("runner", "stages", "Runs the experiments job by job; a finished job is never repeated.")]),
    ("2.5 Backtest, tables and figures (Sections 3.8 and 4)", [
        ("backtesting", "Gate 3 backtest", "Long/short rule, next-open execution, trading costs and short-borrow fee."),
        ("analysis", "tables", "Every results table of the main pipeline, written as CSV."),
        ("visualization", "figures", "Figures 2, 3 and S1-S9.")]),
]
for head, mods in GROUPS:
    md("### " + head)
    for name, title, text in mods:
        module(f"src/{name}.py", title, text)
md("### 2.6 Helper scripts")
module("tools/cadence_worker.py", "share one series between sessions", "Computes selected 50-origin blocks of one every-origin series.")
module("tools/validate_results.py", "independent validation", "Recomputes the main numbers from the forecast files without importing `src`.")

# ------------------------------------------------------------------ 3
md("## 3. Unit tests\n\nAmong others: changing prices after an origin must leave every input, scale, regime label and forecast up to that origin unchanged.")
for name, title in (("test_data_leakage", "no use of future data"), ("test_forecast_alignment", "origins, targets and returns"),
                    ("test_statistical_metrics", "Pesaran-Timmermann, Diebold-Mariano, Clark-West, Holm"),
                    ("test_backtesting", "positions, costs and timing")):
    code(f"%%writefile {{CODE}}/tests/{name}.py\n# {title}\n" + (ROOT / "tests" / f"{name}.py").read_text(encoding="utf8"), hidden=True)
code("!python -m pytest -q tests 2>&1 | tee {ROOT}/results/logs/pytest.txt")

# ------------------------------------------------------------------ 4
md("""
## 4. Data

Downloads the ten stocks and `^VIX` (2011-2025), keeps raw and processed copies apart and applies the eligibility rules. Existing raw files are reused. Yahoo rescales adjusted closes after each later dividend, so price levels of a new download can differ from the reported run by a constant factor per stock; returns do not change.
""")
code("""
if not os.path.exists(f'{ROOT}/data/metadata/environment_metadata.json'):
    !python -m src.runner env
!python -m src.runner data
""")

# ------------------------------------------------------------------ 5
md("## 5. Experiments\n\nSkipped when `RUN_TRAINING = False`. Progress goes to `results/logs/`, forecasts to `results/predictions/`.\n\n### 5.1 Random walk, ARIMA and Prophet (CPU)")
code("if RUN_TRAINING:\n    !python -m src.runner cpu")
md("### 5.2 LSTM and PatchTST: tuning and forecasts every 63 days (GPU)\n\nTunes both networks per ticker and window, then writes the 63-day forecasts that the cadence study compares with.")
code("if RUN_TRAINING:\n    !python -m src.runner gpu --parts main")
md("### 5.3 Exogenous-feature LSTMs (Section 4.5)\n\nLSTM with VIX or volume as a second input; primary window, one day, retrained every 63 days.")
code("if RUN_TRAINING:\n    !python -m src.runner gpu --parts exog")
md("""
### 5.4 Retraining at every origin: Headline Protocol and cadence study (Section 4.7)

Retrains the LSTM and PatchTST at every origin for all ten tickers (primary window at 1, 5 and 21 days, secondary window at 1 day). Each series is saved in blocks of 50 origins and assembled when all blocks exist. To share a series between sessions, use `tools/cadence_worker.py <ticker> <window> <model> <mod> <rem>`, which computes the blocks `i` with `i % mod == rem`.
""")
code("""
# optional, one share of one series:  !python tools/cadence_worker.py MSFT secondary patchtst 2 0
if RUN_TRAINING:
    !python -m src.runner cadence
done = glob.glob(f'{ROOT}/results/predictions/cadence/*_every_origin__*.parquet')
print(len(done), 'of 80 every-origin series complete')
""")
md("### 5.5 Training time and inference latency (Section 4.8)")
code("if RUN_TRAINING and not os.path.exists(f'{ROOT}/results/metrics/latency_raw.csv'):\n    !python -m src.runner latency")

# ------------------------------------------------------------------ 6
md("## 6. Tables and figures\n\nComputed from the saved forecasts; no model is trained here.")
code("!python -m src.analysis\n!python -m src.visualization")

# ------------------------------------------------------------------ 7
md("## 7. Results\n\nThe 95 percent bootstrap intervals of the paper come from a separate script (Part 9), so the tables here show point estimates.")
code("""
import pandas as pd
from IPython.display import Image, display

pd.set_option('display.width', 200, 'display.max_columns', 40, 'display.max_rows', 200)
MODEL = {'rw': 'Random walk', 'arima': 'ARIMA', 'lstm': 'LSTM', 'patchtst': 'PatchTST', 'always_up': 'Buy-and-hold',
         'lstm_vix': 'LSTM + VIX', 'lstm_volume': 'LSTM + volume', 'prophet_default': 'Prophet (default)',
         'prophet_reconfigured': 'Prophet (reconfigured)'}

def table(name, columns=None, query=None, digits=2):
    d = pd.read_csv(f'{ROOT}/results/tables/{name}.csv')
    d = d.query(query) if query else d
    d = d[columns] if columns else d
    display(d.assign(model=d.model.replace(MODEL)).round(digits).reset_index(drop=True) if 'model' in d else d.round(digits).reset_index(drop=True))

def figure(name, width=850):
    display(Image(filename=f'{ROOT}/figures/{name}.png', width=width))
""")
RES = [
    ("7.1 Gate 1: magnitude error (Section 4.1, Table 4, Figure 2)", """
table('overall_metrics', ['test_window', 'model', 'rmse', 'mae', 'mape', 'mase', 'rel_rmse_vs_rw'],
      "experiment == 'main' and horizon == 1 and model != 'rw_drift'", 3)
table('diebold_mariano_summary', query='horizon == 1')
figure('fig05_actual_vs_predicted_aapl')"""),
    ("7.2 Gate 2: directional accuracy (Section 4.2, Tables 5 and 6)", """
table('directional_accuracy', ['ticker', 'model', 'dir_acc', 'pred_up_pct', 'actual_up_pct', 'pt_p', 'pt_p_holm'],
      "test_window == 'primary' and model in ['arima', 'lstm', 'patchtst']", 3)
table('overall_metrics', ['test_window', 'model', 'dir_acc', 'pred_up_pct', 'actual_up_pct', 'sig_holm_count', 'pt_undefined_count'],
      "experiment == 'main' and horizon == 1 and model in ['arima', 'lstm', 'patchtst']", 1)"""),
    ("7.3 Calm and turbulent days (Section 4.3, Table 7, Figures S5 and S6)", """
table('per_regime_metrics', ['test_window', 'volatility_regime', 'model', 'n_forecasts', 'nrmse_pct', 'dir_acc', 'actual_up_pct', 'sig_holm_count'],
      "experiment == 'main' and horizon == 1")
figure('fig06_directional_accuracy_regimes')
figure('fig07_rmse_regimes')"""),
    ("7.4 Horizons of 1, 5 and 21 days (Section 4.4, Table 8, Figure S7)", """
table('multi_horizon_metrics', ['horizon', 'model', 'rmse', 'rel_rmse_vs_rw', 'dir_acc', 'actual_up_pct', 'sig_holm_count'], digits=3)
figure('fig08_multi_horizon')"""),
    ("7.5 Exogenous features (Section 4.5, Table S8, Figure S8)", """
table('exogenous_feature_metrics', ['model', 'rmse', 'mae', 'mape', 'dir_acc', 'sig_holm_count'])
figure('fig09_exogenous_features')"""),
    ("7.6 Gate 3: trading backtest (Section 4.6, Figure 3, Table E5)\n\nNext-open execution, 10 bps per round trip, no borrow fee. Table 9 adds the bootstrap intervals (Part 9).", """
table('transaction_cost_sensitivity', ['test_window', 'strategy', 'model', 'sharpe', 'ann_return_pct', 'max_drawdown_pct', 'turnover_pct_per_period'],
      "horizon == 1 and timing == 'executable' and cost_round_trip_bps == 10 and borrow_bps == 0")
figure('fig10_backtest_equity_curves')"""),
    ("7.7 Retraining cadence (Section 4.7, Table S9, Figure S9)", """
table('retraining_sensitivity', ['ticker', 'test_window', 'model', 'cadence', 'rmse', 'dir_acc', 'delta_rmse_pct', 'delta_da_pp'],
      "horizon == 1 and ticker in ['AAPL', 'MSFT']", 3)
figure('fig11_retraining_cadence')"""),
    ("7.8 Training time and latency (Section 4.8, Table S10)", "table('latency_benchmark', digits=1)"),
    ("7.9 Error analysis (Section 4.9, Table S11)\n\nConditioned on the realised outcome; not a trading rule.", """
table('error_analysis', ['test_window', 'model', 'error_rate_pct', 'false_up_share_of_errors_pct', 'err_small_moves_pct', 'err_large_moves_pct', 'sd_ratio_pred_over_actual'],
      digits=3)"""),
    ("7.10 Prophet (Appendix C, Tables C2 and C4)", """
for name in ('prophet_default_results', 'prophet_reconfigured_results'):
    table(name, ['test_window', 'model', 'rmse', 'rel_rmse_vs_rw', 'dir_acc'], digits=3)"""),
]
for head, body in RES:
    md("### " + head)
    code(body)

# ------------------------------------------------------------------ 8, 9
md("## 8. Validation\n\nRecomputes errors, hit rates, Pesaran-Timmermann p-values and Holm corrections directly from the forecast files, without the pipeline code.")
code("!python tools/validate_results.py {ROOT}")
md("""
## 9. Not in this notebook

These parts of the paper are separate scripts in the repository. They need the forecasts saved above.

| Analysis | Paper | Command |
|---|---|---|
| Bootstrap intervals, Newey-West tests, 75th-percentile threshold | Tables 5, 6, 8, E1-E4 | `python -m src.reviewer_analysis` |
| Tuned PatchTST and repeated seeds (training) | Tables E6, E7 | `python -m src.robustness_runs queue` |
| Effect sizes, Gate 3 tables with intervals | Tables 9, S7, E11, E13 | `python -m extra.effect_sizes_gate3` |
| Close-to-close execution, exposure-matched benchmark | Table E14 | `python -m extra.gate3_checks` |
| Statistical power | Appendix E.10 | `python -m extra.power_analysis` |
| Logistic regression, gradient boosting, DLinear | Table 10 | `python -m extra.additional_baselines` |
| Tests on log-return errors | Table E12 | `python -m extra.log_return_tests` |
| Rebuilt published design | Box 1 | `python -m extra.box1_rebuilt_design` |
""")

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:03d}"
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf8", newline="\n")
print(OUT, len(cells), "cells")
