# Implementation notes

Choices that the study design left open and notes on how the experiments were run (Appendix A, item xii of the
Supplementary Material). Departures from the initial design are listed in Appendix A itself.

## Models and training

- **PatchTST implementation.** `transformers.PatchTSTForPrediction` (Hugging Face): RevIN-style "std" scaling, BatchNorm,
  learnable positional encoding, flatten head, channel-independent. Fixed settings: 3 layers, 8 heads, model dimension 64,
  feed-forward dimension 128, dropout 0.2, Adam with learning rate 1e-4. Only the patch length (4, 8 or 16, stride equal to
  the patch length) is tuned in the headline runs.
- **Patches and window.** If the window is not a multiple of the patch length, the oldest observations are dropped, not padded.
- **PatchTST target.** The model forecasts the log-price path relative to the last price; step h of the path is the h-day log-return.
- **Tuning budget.** LSTM: 25 TPE trials (seed 42). PatchTST: 3 patch lengths. The 25-trial PatchTST search of Table E6 is a robustness check.
- **Validation anchors.** Validation uses the last 10 percent of the training anchors. All Optuna trials share the same
  anchors (starting at index 120, the longest window); training and validation targets are separated by the horizon.
- **Horizons.** The networks are trained directly for 1, 5 and 21 days; ARIMA uses its h-step forecast.
- **ARIMA.** The order is selected once on the initial training window (stepwise, AIC, KPSS, p and q up to 5, d up to 2);
  the coefficients are updated at every origin (at most 10 iterations).
- **Exogenous inputs.** The VIX is aligned to each stock's trading days and filled forward from earlier values only.
  Volume enters as the daily log-change divided by its training standard deviation.
- **Prophet.** Refitted every 5 test days; CRPS derived from the 80 percent interval under a normal approximation.

## Evaluation

- **Backtest timing.** Next-open execution (reported) and close-to-close execution (check) are both computed. At 21 days only
  non-overlapping positions are used.
- **MASE** is scaled by the in-sample mean absolute first difference of the training prices. Prices and daily moves are larger in
  the test windows, so every model, the random walk included, has a MASE of about 4; a value above 1 does not mean that a model is worse than the random walk.
- **The 52 percent criterion at 21 days** is met by every model, but the always-up rule exceeds it by more, so it is not read as a positive finding.
- **Undefined tests.** For META in the primary window the selected ARIMA(0,1,0) equals the random walk, so the Diebold-Mariano
  test is undefined and counted as "not different".

## How the experiments were run

- **Cadence study.** The LSTM and PatchTST were first retrained at every origin for AAPL and MSFT. The pre-stated bound was exceeded,
  so all ten tickers were run at every origin: 80 series in 1,250 blocks of up to 50 origins (`src/runner.py`, `tools/cadence_worker.py`).
- **Machines.** The blocks were spread over Google Colab, Kaggle and Lightning AI sessions and personal computers (one test block ran
  on Modal), with the same code, tuned settings, seed and training rule. PyTorch and `transformers` builds differed between platforms.
- **Differences between devices.** Repeating a block on the same platform gives the same forecasts to about 1e-5 USD; another device
  or library build can move single forecasts by up to about 0.5 USD. Where a block existed twice, the copy that was stored first was kept.
- **Computation times.** `results/runs/cadence_block_times.csv` holds the measured time of each block. For part of the blocks no
  time was recovered; a series total is reported only when all of its blocks have a measured time.
- **Resumed Optuna study.** The secondary-window LSTM study of GOOGL was interrupted after trial 16 and resumed to 25 trials. The sampler
  restarts from its seed on resuming, so the later proposals can differ from those of an uninterrupted run.
- **Repeated seeds.** Three of the 32 additional runs used a CPU, the others a GPU.
- **Gradient boosting (Table 10).** The saved forecasts of the additional baselines were fitted on a separate download of the
  same prices, whose daily returns differ by at most about 2e-6. Logistic regression and DLinear are not sensitive to this; the
  gradient-boosted trees are, because their splits depend on binned inputs. Refitting them on the prices of the main run changes 0-6
  percent of the predicted directions per series: the average hit rate moves from 52.0 to 52.1 percent (primary) and stays at 52.4
  (secondary), the difference in Sharpe ratio from buy-and-hold moves from -0.99 to -1.00 and from -0.48 to -0.43, and the one
  Holm-significant primary ticker (AAPL, adjusted p = 0.049) is no longer significant. No gate result changes. Table 10
  reports the saved forecasts.
- **Box 1.** The min-max LSTMs were run on a CPU, the return-scaled LSTMs on a Colab T4 GPU.
