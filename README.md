# XAUUSD Multi-Strategy ML Portfolio Bot

Extensible MetaTrader 5 + Python framework for running independent
machine-learning trading strategies on XAUUSD.

## Current strategies

### V03H_F002_SELL

- M15
- SELL
- Random Forest / ONNX
- 300 locked features
- percentile-rank decision
- current operational rank threshold: 0.90
- SL: 1 ATR
- TP: 2 ATR
- max hold: 32 M15 bars
- magic: 7300201

### V05H_BUY

- M5
- BUY
- Random Forest / ONNX
- 830 locked features
- probability decision
- cutoff: 0.9391089677810669
- SL: 1.5 ATR
- TP: 2 ATR
- max hold: 6 M5 bars
- magic: 7300501

The strategies execute independently. One model does not veto another.

## Architecture

    MetaTrader 5
         |
         v
    P8A1 MTF Bar Exporter
         |
         +-- M5
         +-- M15
         +-- H1
         +-- H4
         +-- D1
         |
         v
    Python feature pipelines
         |
         +--> V03H SELL
         |
         +--> V05H BUY
         |
         v
    Multi-Strategy Engine
         |
         v
    portfolio/inbox/*.signal
         |
         v
    Portfolio LIVE V02 EA
         |
         v
    Independent MT5 positions

## Requirements

- Windows with MetaTrader 5
- WSL2 Ubuntu recommended for Python runtime
- Python 3
- MT5 hedging account strongly recommended if simultaneous BUY and
  SELL positions should remain independent

## Selected features and Qlib DDG-DA

The raw source data is under `dataset\train` and `dataset\test`. These are
single-symbol XAUUSD ZIP archives containing tick CSVs (`Symbol`, `Timestamp`,
`Bid`, `Ask`): train years 2019–2024 and test years 2025–2026. The dataset
builder now reads these archives in chunks; `--ticks-root` defaults to
`onnx-models\dataset`.

To convert the CSV inside each ZIP archive into a Parquet file beside it, run
this from `onnx-models`:

    ..\.venv\Scripts\python.exe scripts\convert_tick_archives_to_parquet.py --dataset-root dataset --chunk-rows 500000

The converter processes both `dataset\train` and `dataset\test`, preserving
their separate folders and leaving the ZIP files unchanged. It refuses to
overwrite an existing Parquet file; remove or rename only the specific output
Parquet you intend to regenerate before rerunning. For training data
preparation, continue to pass `--ticks-root dataset\train` to the dataset
builder so it cannot read the 2025–2026 test files.

`scripts/dataset_builder.py` and `scripts/feature_pipeline.py` use
`selected_features.csv`, excluding features marked
`correlated_duplicate` or `constant` in `feature_selection_report.csv`.
The 428 selected names are candidates, not a promise of 428 final model
inputs: the pipeline also drops features that are constant, mostly missing,
or near-duplicates in the training portion. The exact emitted names and
reasons for candidate features not emitted are recorded in `manifest.json`;
the dataset's model inputs are exactly its `feature_names` list. Context
features currently cover M5, M15, and H1; H4 and D1 are not included in this
dataset contract. Older model contracts (300 and 830 inputs) belong to
different model versions and include features outside the current selection,
so they should not be mixed into this pipeline.

After building a dataset, print and audit the model feature list with:

    python scripts/check_pipeline_features.py --dataset-dir PATH_TO_DATASET

Build the training dataset from 2019 through 2024. The end timestamp is
exclusive, so `2025-01-01` includes data through `2024-12-31`. Point
`--ticks-root` at `dataset\train` so the builder does not read the separate
2025–2026 test files:

    ..\.venv\Scripts\python.exe scripts\dataset_builder.py --ticks-root dataset\train --output-dir runs\dataset_train --start 2019-01-01T00:00:00Z --end 2025-01-01T00:00:00Z --initial-train-bars 500000 --test-bars 50000 --step-bars 50000 --warmup-days 20

This overwrites existing `dataset.parquet`, `tasks.parquet`,
`preprocessor_state.json`, and `manifest.json` files in `runs\dataset_train`.
Choose a different `--output-dir` to keep an existing build.

After the 2019–2024 dataset is built, prepare the test dataset with its saved
preprocessor. The loader uses the 2024 data for feature warm-up and only labels
rows from 2025–2026 as test examples:

    ..\.venv\Scripts\python.exe scripts\dataset_builder.py --ticks-root dataset --output-dir runs\dataset_test --preprocessor-state runs\dataset_train\preprocessor_state.json --start 2025-01-01T00:00:00Z --end 2027-01-01T00:00:00Z --initial-train-bars 500000 --test-bars 50000 --step-bars 50000 --warmup-days 20

The test dataset output directory is also overwritten if reused. The saved
preprocessor state must come from the matching training dataset.

The single-instrument M1 DDG-DA runner consumes the builder's prepared
`dataset.parquet`, `tasks.parquet`, and adjacent `manifest.json`:

    ..\.venv-ddgda\Scripts\python.exe scripts\train_ddg_da.py --data runs\dataset_train\dataset.parquet --output-dir runs\ddg_da --target buy_target_label
    ..\.venv-ddgda\Scripts\python.exe scripts\train_ddg_da.py --data runs\dataset_train\dataset.parquet --output-dir runs\ddg_da --target sell_target_label

Run these after building the dataset, using the Python 3.12 environment with
`requirements-ddgda.txt`. Each command creates a new run directory; use the
matching target's `sample_weights.parquet` in the TFT command below. The runner validates
the M1 timestamps, row indices, target mask, and purged chronological task
windows. It uses Qlib's differentiable weighted-ridge proxy, but replaces the
native cross-sectional IC signal with temporal block contexts and held-out MSE.
The proxy includes an intercept so it can learn the label mean.
The meta-model trains on the first 70% of tasks, selects its checkpoint on the
next 10%, and reports MSE on the final 20% without using those tasks for
training or checkpoint selection. It exports one timestamp-aligned
`sample_weights.parquet` for usable rows in the training dataset. The proxy
uses up to 30 features selected by correlation on the first task's training
rows; the TFT should continue using the full `feature_names` list in the
dataset manifest. Each exported block's weight uses only the preceding block's
feature/label summary, excluding the label-horizon purge; the first block uses a
zero-history context. Normalize weights inside the downstream training split
only, never using evaluation rows.

Compare the proxy methods (uniform ridge, causal DDG-DA weighted ridge,
Reptile, a zero-initialized linear-adaptation control, and a constant train-mean
baseline) on the same chronological tasks with:

    ..\.venv-ddgda\Scripts\python.exe scripts\compare_meta_learning.py --data runs\dataset_train\dataset.parquet --output-dir runs\ddg_da

This evaluates proxy MSE only, not TFT or trading performance. Its current
tasks 24-30 were used in earlier evaluations, so the comparison is exploratory
and is not a fresh untouched test.

The run directory also contains `ddgda_meta_model.pt` and a manifest with
validation metrics and the exact proxy feature list. This adapts DDG-DA for
one XAUUSD stream; it does not train the TFT or an RL policy. Evaluate the
held-out MSE against the uniform-weight baseline before using the exported
weights downstream. Raw tick archives are not valid trainer input: build the
M1 dataset and task index first.

## TFT training: DDG-DA vs. Reptile

The TFT trainer runs a paired 2x2 comparison for one target direction. It
crosses random versus Reptile initialization with uniform versus DDG-DA sample
weighting, using three paired seeds by default. This separates the effect of
initialization from the effect of weighting. It uses all `feature_names` from
the dataset manifest and a 64-row M1 encoder window by default. Features from
the just-closed signal bar are decoder-known; the label describes a trade
entered at the next M1 bar open. The output is three class probabilities:
stop (`-1`), timeout (`0`), or profit (`+1`), not a price forecast.

The chronological tasks are split into DDG-DA training, DDG-DA tuning, TFT
validation, and a later reserved holdout. DDG-DA tuning tasks are excluded from
TFT fitting and validation. Each arm reports unweighted cross-entropy, a
training-class-frequency baseline, accuracy, balanced accuracy, macro-F1, a
confusion matrix, and gross validation P&L. Checkpoints are selected by
validation log loss, then scored once on the later held-out training tasks; those
scores do not affect fitting or checkpoint selection. The P&L includes bid/ask
spread but not commission or slippage, and does not select checkpoints. The
training run does not read the 2025 and 2026 test files.

The dataset builder stores raw signal-bar ATR in `label_atr_14` for exact
validation replay; this column is not a model feature. Rebuild the prepared
dataset and DDG-DA weights before training if the Parquet does not contain this
column and its normalized ATR feature was clipped. The trainer rejects clipped
values rather than inventing a raw ATR from them.

To keep memory use bounded, the default takes the last 2,048 prediction rows
from each training task. Masked endpoints may be included, but they do not
contribute to the loss. Increase `--rows-per-task` to use more rows. The
configured cap is recorded in the run manifest. Checkpoints are written as
`tft_<initialization>_<weighting>_seed<seed>.pt`; the run manifest records every
seed, arm, metric, and artifact.

Run the buy comparison (replace `buy_target_label_NEW_RUN` with the directory
created by the buy DDG-DA run):

    ..\.venv\Scripts\python.exe scripts\train_tft_meta.py --data runs\dataset_train\dataset.parquet --output-dir runs\tft_meta --target buy_target_label --ddgda-weights runs\ddg_da\buy_target_label_NEW_RUN\sample_weights.parquet --seeds 43 44 45

Run the sell comparison with the matching sell weights:

    ..\.venv\Scripts\python.exe scripts\train_tft_meta.py --data runs\dataset_train\dataset.parquet --output-dir runs\tft_meta --target sell_target_label --ddgda-weights runs\ddg_da\sell_target_label_NEW_RUN\sample_weights.parquet --seeds 43 44 45

Replace each `*_NEW_RUN` with the run directory created for that target.
For a quick single-seed run, replace `--seeds 43 44 45` with `--seed 43`.
The TFT output still requires a separate decision policy and net-of-costs
backtest before drawing any profitability conclusions.

After both test Parquet files and the TFT checkpoints are ready, evaluate each
target on the full 2025–2026 period. Use the exact model run directory produced
by training and the converted test quote files:

    ..\.venv\Scripts\python.exe scripts\evaluate_tft.py --data runs\dataset_test\dataset.parquet --training-data runs\dataset_train\dataset.parquet --model-dir runs\tft_meta\buy_target_label_BUY_TFT_RUN --output-dir runs\tft_test --target buy_target_label --ticks-root dataset\test
    ..\.venv\Scripts\python.exe scripts\evaluate_tft.py --data runs\dataset_test\dataset.parquet --training-data runs\dataset_train\dataset.parquet --model-dir runs\tft_meta\sell_target_label_SELL_TFT_RUN --output-dir runs\tft_test --target sell_target_label --ticks-root dataset\test

Replace the model-run placeholders with the actual timestamped run directories.
The evaluator checks that test features and preprocessing match training,
streams the test Parquet in bounded batches, and reports unweighted
cross-entropy, classification metrics, and gross quote-based P&L for every
checkpoint in that run. P&L includes bid/ask spread but excludes commission
and slippage. Results are saved under a new timestamped folder in
`runs\tft_test`; these test scores must not be used to select checkpoints or
tune thresholds.

## Installation

Clone this repository:

    git clone <YOUR_GITHUB_REPOSITORY>
    cd xauusd-multi-strategy-ml-portfolio

Create an environment:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

Download the models from Hugging Face:

    python3 scripts/download_models.py

The configured Hugging Face account is:

    addyAIMLprojects

Model repositories:

    addyAIMLprojects/xauusd-v03h-sell
    addyAIMLprojects/xauusd-v05h-buy

For private model repositories, authenticate first:

    hf auth login

Validate:

    python3 scripts/validate_runtime.py

## MetaTrader setup

Compile these in MetaEditor:

    mt5_ea/XAUUSD_MTF_BAR_EXPORTER_P8A1.mq5
    mt5_ea/XAUUSD_STRATEGY_PORTFOLIO_LIVE_V02.mq5

Attach the P8A1 exporter to the broker's XAUUSD symbol.

Attach Portfolio LIVE V02 to one XAUUSD chart.

Do not run the legacy P7 or Portfolio V01 executor simultaneously.

For first testing:

    InpExecutionEnabled = false

Then run Python:

    python3 scripts/xauusd_multi_strategy_engine_v01.py       --config config/multi_strategy_portfolio.json

## MT5 Common Files

The runtime attempts automatic discovery.

On Windows, it checks `%APPDATA%\MetaQuotes\Terminal\Common\Files`.
In WSL, it searches the Windows user profiles.

To override it:

PowerShell:

    $env:XAU_MT5_COMMON_FILES = "$env:APPDATA\MetaQuotes\Terminal\Common\Files"

WSL:

    export XAU_MT5_COMMON_FILES="/mnt/c/Users/YOURUSER/AppData/Roaming/MetaQuotes/Terminal/Common/Files"

Expected runtime structure:

    Common/Files/xau_signals/
      xauusd_m5_bars.csv
      xauusd_m15_bars.csv
      xauusd_h1_bars.csv
      xauusd_h4_bars.csv
      xauusd_d1_bars.csv
      portfolio/
        inbox/
        processed/
        rejected/
        expired/
        queue.txt
        strategy_contracts.csv

## Adding future strategies

Strategies are registered in:

    config/multi_strategy_portfolio.json

Each strategy has its own:

- feature builder
- model
- timeframe
- direction
- decision rule
- threshold
- ATR trade contract
- maximum hold
- unique magic number

The execution framework is designed so future strategies do not need
to be hardcoded by model name.

## Important

The included models depend on exact feature contracts. Do not reorder
or substitute model features without validating or retraining the model.

Market timestamps must use correct UTC semantics.

## Risk notice

This is experimental trading software.

Historical or backtested performance does not guarantee future
performance. Leveraged trading can result in substantial losses.

Test on a demo account before any live deployment.
