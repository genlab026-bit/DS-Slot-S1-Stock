# Can Deep Learning Beat a Random Walk?

Code, settings and saved forecasts for *Can Deep Learning Beat a Random Walk? A Walk-Forward, Directional, and Cost-Aware
Evaluation of ARIMA, LSTM, and PatchTST*. Ten US large caps, daily data 2011-2025, two test windows (2023-2025 and
2018-2020), three gates: forecast error, direction, and trading value after costs.

The backtest is an offline historical simulation. Nothing here connects to a broker or places orders.

## Quick start: every number without training

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements_lock.txt pytest psutil     # exact versions, Python 3.13
python -m pytest -q tests
python run_all.py                # downloads the prices; saved forecasts are reused, then tables and figures
python -m extra.run_extra        # additional analyses (separate from run_all.py)
python tools/validate_results.py .
```

The raw Yahoo Finance files are not redistributed; `src/data_collection.py` downloads them. Yahoo rescales adjusted closes
after later dividends, so price levels of a new download can differ by a constant factor per stock. The forecast files
hold the prices of the reported run, so errors, hit rates and tests do not depend on a new download.
A new download rewrites `data/metadata/data_collection_meta.json`, the retrieval record of the reported run.

## Full run with training

Delete the forecasts you want to compute again from `results/predictions/`, or set `STOCK_ROOT` to an empty folder, then:

```bash
python run_all.py --smoke        # short check: 30 origins per series, 3 Optuna trials
python run_all.py                # a GPU is strongly recommended
```

An interrupted run continues with the same command. Retraining at every origin is by far the longest part: in the recorded
runs one one-day series took 1.4-3.6 hours for the LSTM and 6.6-9.5 hours for PatchTST, and there are 80 series.
`tools/cadence_worker.py` shares a series between machines.

## Folders

| Folder | Content |
|---|---|
| `run_all.py` | experiments, main tables and figures |
| `src/` | data, models, walk-forward engine, statistical tests, backtest, tables, figures |
| `extra/` | additional analyses, not called by `run_all.py` |
| `notebooks/` | the main pipeline as one Colab/Kaggle notebook (built by `tools/make_notebook.py`) |
| `tests/` | unit tests: leakage, alignment, statistical tests, backtest |
| `tools/` | block worker, independent validation, notebook builder |
| `configs/` | the settings of `src/config.py` as YAML |
| `data/metadata/` | retrieval record, hardware and software of the latency benchmark |
| `results/predictions/` | saved forecasts with realised prices: `main` (random walk, ARIMA, and the 63-day LSTM and PatchTST), `cadence` (LSTM and PatchTST retrained at every origin), `exog`, `prophet`, `robust`, `baselines`, `box1` |
| `results/tables/` | every table as CSV, including the selected settings per ticker |
| `docs/implementation_notes.md` | open design choices and how the experiments were run |

## What each script runs

| | `run_all.py` | notebook | separate script |
|---|---|---|---|
| Random walk, ARIMA, LSTM, PatchTST, Prophet (all tickers, both windows) | yes | yes | |
| Exogenous-feature LSTMs (primary window) | yes | yes | |
| Cadence study, latency benchmark | yes | yes | |
| Tuned PatchTST, repeated seeds | yes | no | |
| Bootstrap intervals, Newey-West tests, regime threshold | yes | no | |
| Effect sizes, Gate 3 tables, power, additional baselines, log-return tests, Box 1 | no | no | `extra/` |

**Retraining.** Headline Protocol: the LSTM and PatchTST are retrained at every origin. Computational-Budget Sensitivity Protocol:
every 63 test days, used for the exogenous-feature LSTMs, the cadence comparison, the tuned PatchTST, the repeated seeds and
the walk-forward LSTMs of Box 1.

## Where each table and figure comes from

CSV files are in `results/tables/`.

| Paper | Script | File |
|---|---|---|
| Table 4 | `src.analysis` | `overall_metrics.csv`, `diebold_mariano_summary.csv` |
| Table 5 | `src.analysis`, `src.reviewer_analysis` | `directional_accuracy.csv`, `ci_directional_per_ticker.csv` |
| Table 6 | `src.reviewer_analysis` | `ci_directional_average.csv`, `overall_metrics.csv` |
| Table 7 | `src.analysis` | `per_regime_metrics.csv` |
| Table 8 | `src.analysis`, `src.reviewer_analysis` | `multi_horizon_metrics.csv`, `ci_directional_average.csv` |
| Table 9 | `extra.effect_sizes_gate3` | `gate3_performance_average.csv` |
| Table 10 | `extra.additional_baselines` | `baselines_summary.csv` |
| Box 1 | `extra.box1_rebuilt_design` | `box1_results.csv` |
| Table S1 | `src.analysis` | `dataset_stats.csv` |
| Tables S2-S4, S6 (selected settings) | `src.analysis` | `arima_config.csv`, `lstm_config.csv`, `patchtst_config.csv` |
| Table S7 | `extra.effect_sizes_gate3` | `gate2_effects_average.csv` |
| Table S8 | `src.analysis` | `exogenous_feature_metrics.csv` |
| Table S9 | `src.analysis` | `retraining_sensitivity.csv`, `retraining_sensitivity_dm.csv` |
| Table S10 | `src.analysis` | `latency_benchmark.csv` |
| Table S11 | `src.analysis` | `error_analysis.csv` |
| Table B1 | `src.analysis` | `pooled_pt_statistics.csv`, `pooled_pt_exogenous.csv` |
| Tables C2, C4 | `src.analysis` | `prophet_default_results.csv`, `prophet_reconfigured_results.csv` |
| Table E1 | `src.reviewer_analysis` | `ci_directional_average.csv` |
| Table E2 | `src.reviewer_analysis` | `hac_tests_summary.csv` |
| Tables E3, E4 | `src.reviewer_analysis` | `regime_day_counts.csv`, `regime_threshold_metrics.csv` |
| Table E5 | `src.analysis` | `transaction_cost_sensitivity.csv` |
| Tables E6, E7 | `src.robustness_runs`, `src.reviewer_analysis` | `robustness_budget_protocol.csv` |
| Tables E8-E10 | `src.reviewer_analysis` | `hac_tests.csv` |
| Table E11 | `extra.effect_sizes_gate3` | `gate2_effects_per_ticker.csv` |
| Table E12 | `extra.log_return_tests` | `dm_log_returns.csv`, `dm_log_returns_summary.csv` |
| Table E13 | `extra.effect_sizes_gate3` | `gate3_performance_per_ticker.csv` |
| Table E14 | `extra.gate3_checks` | `gate3_checks.csv` |
| Appendix E.10 | `extra.power_analysis` | `power_per_ticker.csv`, `power_gate2.csv` |
| Figure 1 | `extra.gate_diagram` | `figures/figure_1_gates.png` |
| Figures 2, 3, S1-S9 | `src.visualization` | `figures/`, paper numbers in `figure_manifest.csv` |

Tables 1-3, 11, S5, C1, C3 and D1 describe the design, the gates or prior studies and are not computed.

## Licence

MIT, see `LICENSE`. The licence covers the code, not the Yahoo Finance data.
