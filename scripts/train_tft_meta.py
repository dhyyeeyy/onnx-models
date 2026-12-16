"""Run a paired 2x2 DDG-DA and Reptile XAUUSD TFT comparison."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ddg_da import (
    META_TRAIN_FRACTION,
    META_TUNE_FRACTION,
    validate_label_purge,
    validate_m1_tasks,
)

CLASS_TO_LABEL = {0: -1, 1: 0, 2: 1}
TFT_VALIDATION_FRACTION = 0.1
DEFAULT_ENCODER_LENGTH = 64
DEFAULT_ROWS_PER_TASK = 2048
DEFAULT_HIDDEN_SIZE = 16
DEFAULT_BATCH_SIZE = 128
DEFAULT_EPOCHS = 5
DEFAULT_REPTILE_ITERATIONS = 50
DEFAULT_REPTILE_INNER_STEPS = 3
DEFAULT_REPTILE_META_STEP = 0.1
TRAIN_LOG_POINTS_PER_EPOCH = 100
REPTILE_PROGRESS_INTERVAL = 10


def _tft_components():
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    from pytorch_forecasting.metrics import CrossEntropy

    return TemporalFusionTransformer, TimeSeriesDataSet, NaNLabelEncoder, CrossEntropy


def _masked_cross_entropy(prediction: torch.Tensor, y) -> torch.Tensor | None:
    targets, sample_weights = y
    if isinstance(targets, list) or sample_weights is None:
        raise ValueError("TFT batches must contain one target tensor and sample weights")
    targets = targets.reshape(-1).long()
    sample_weights = sample_weights.reshape(-1).to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    if targets.numel() != sample_weights.numel():
        raise ValueError("TFT target and sample-weight shapes do not match")
    if not torch.isfinite(sample_weights).all() or (sample_weights < 0).any():
        raise ValueError("TFT sample weights must be finite and non-negative")
    weight_sum = sample_weights.sum()
    if weight_sum.item() == 0:
        return None
    per_target_loss = torch.nn.functional.cross_entropy(
        prediction.reshape(-1, prediction.size(-1)),
        targets,
        reduction="none",
    )
    return (per_target_loss * sample_weights).sum() / weight_sum


def make_task_splits(
    windows: list[dict[str, int]],
) -> tuple[list, list, list, list]:
    if len(windows) < 7:
        raise ValueError(
            "TFT comparison needs at least seven chronological tasks for "
            "training, DDG-DA tuning, TFT validation, and holdout"
        )
    train_count = max(
        2,
        min(len(windows) - 2, int(len(windows) * META_TRAIN_FRACTION)),
    )
    tune_count = max(
        1,
        min(len(windows) - train_count - 1, int(len(windows) * META_TUNE_FRACTION)),
    )
    validation_count = max(
        1,
        min(
            len(windows) - train_count - tune_count - 1,
            int(len(windows) * TFT_VALIDATION_FRACTION),
        ),
    )
    tune_stop = train_count + tune_count
    validation_stop = tune_stop + validation_count
    return (
        windows[:train_count],
        windows[train_count:tune_stop],
        windows[tune_stop:validation_stop],
        windows[validation_stop:],
    )


def _segment_specs(
    windows: list[dict[str, int]],
    split: str,
    rows_per_task: int,
    encoder_length: int,
) -> list[dict[str, Any]]:
    specs = []
    for window in windows:
        if split == "train":
            endpoint_stop = window["train_stop_idx"]
            endpoint_start = max(
                window["train_start_idx"] + encoder_length,
                endpoint_stop - rows_per_task,
            )
        else:
            endpoint_start = window["test_start_idx"]
            endpoint_stop = min(
                window["test_stop_idx"],
                endpoint_start + rows_per_task,
            )
        if endpoint_stop - endpoint_start < 2:
            raise ValueError(f"Task {window['task_id']} is too short for TFT sequences")
        specs.append({
            "task_id": window["task_id"],
            "segment_id": f"{split}_{window['task_id']}",
            "endpoint_start": endpoint_start,
            "endpoint_stop": endpoint_stop,
            "read_start": endpoint_start - encoder_length,
        })
    return specs


def load_segment_frames(
    data_path: Path,
    features: list[str],
    target: str,
    mask_name: str,
    weight_by_idx: np.ndarray,
    specs: list[dict[str, Any]],
    *,
    include_raw_atr: bool = False,
    atr_scaler: dict[str, float] | None = None,
) -> list[pd.DataFrame]:
    """Stream only the selected contiguous task segments from the Parquet."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(data_path)
    label_end_name = target.replace("_target_label", "_label_end_timestamp")
    available = set(parquet.schema_arrow.names)
    has_raw_atr = "label_atr_14" in available
    needed = [*features, target, mask_name, "timestamp", label_end_name]
    if include_raw_atr and has_raw_atr:
        needed.append("label_atr_14")
    elif include_raw_atr and atr_scaler is None:
        raise ValueError(
            "Validation P&L needs label_atr_14; rebuild the dataset or provide "
            "an unclipped ATR feature and its preprocessor state"
        )
    missing = sorted(set(needed) - available)
    if missing:
        raise ValueError(f"Training Parquet is missing required columns: {missing[:20]}")

    parts: list[list[pd.DataFrame]] = [[] for _ in specs]
    offset = 0
    for batch in parquet.iter_batches(batch_size=8192, columns=needed):
        batch_stop = offset + batch.num_rows
        for index, spec in enumerate(specs):
            lo = max(offset, spec["read_start"])
            hi = min(batch_stop, spec["endpoint_stop"])
            if lo >= hi:
                continue
            local_start = lo - offset
            frame = batch.slice(local_start, hi - lo).to_pandas()
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
            frame[label_end_name] = pd.to_datetime(
                frame[label_end_name], utc=True, errors="coerce",
            )
            global_indices = np.arange(lo, hi, dtype=np.int64)
            valid = pd.to_numeric(
                frame[mask_name], errors="coerce"
            ).fillna(0).to_numpy(dtype=np.int8) == 1
            labels = pd.to_numeric(
                frame[target], errors="coerce"
            ).to_numpy(dtype=np.float64, na_value=np.nan)
            if not np.isin(labels[valid], [-1.0, 0.0, 1.0]).all():
                raise ValueError(f"{target} contains invalid labels marked usable")
            segment_weights = weight_by_idx[global_indices]
            if (
                not np.isfinite(segment_weights[valid]).all()
                or (segment_weights[valid] <= 0).any()
            ):
                raise ValueError(
                    f"DDG-DA weights are missing or invalid for usable rows in "
                    f"task {spec['task_id']}"
                )

            frame["target_class"] = np.where(valid, labels + 1, 0).astype(np.int64)
            frame["sample_weight"] = np.where(
                valid,
                segment_weights,
                0.0,
            ).astype(np.float32)
            if include_raw_atr:
                replay_candidates = (
                    valid & (global_indices >= spec["endpoint_start"])
                )
                if has_raw_atr:
                    frame["raw_atr_price"] = pd.to_numeric(
                        frame["label_atr_14"], errors="coerce",
                    ).to_numpy(dtype=np.float64)
                    raw_atr = frame["raw_atr_price"].to_numpy()
                    if (
                        not np.isfinite(raw_atr[replay_candidates]).all()
                        or (raw_atr[replay_candidates] <= 0).any()
                    ):
                        raise ValueError(
                            f"Task {spec['task_id']} has invalid raw ATR values"
                        )
                else:
                    scaled_atr = frame["atr_14"].to_numpy(dtype=np.float64)
                    ratio = _recover_atr_ratio(
                        scaled_atr,
                        replay_candidates,
                        atr_scaler,
                        spec["task_id"],
                    )
                    frame["raw_atr_ratio"] = ratio
            frame["segment_id"] = spec["segment_id"]
            frame["time_idx"] = global_indices - spec["read_start"]
            frame["global_time_idx"] = global_indices
            parts[index].append(frame[
                [
                    *features,
                    *(
                        ["raw_atr_price"]
                        if include_raw_atr and has_raw_atr
                        else ["raw_atr_ratio"] if include_raw_atr else []
                    ),
                    "timestamp",
                    label_end_name,
                    "target_class",
                    "sample_weight",
                    "segment_id",
                    "time_idx",
                    "global_time_idx",
                ]
            ])
        offset = batch_stop

    if offset != len(weight_by_idx):
        raise ValueError(
            f"Parquet row count {offset} differs from manifest {len(weight_by_idx)}"
        )

    frames = []
    for spec, chunks in zip(specs, parts):
        if not chunks:
            raise ValueError(f"No dataset rows loaded for task {spec['task_id']}")
        frame = pd.concat(chunks, ignore_index=True)
        expected = spec["endpoint_stop"] - spec["read_start"]
        if len(frame) != expected:
            raise ValueError(
                f"Task {spec['task_id']} expected {expected} contiguous rows, got {len(frame)}"
            )
        feature_values = frame[features].to_numpy(dtype=np.float32)
        if not np.isfinite(feature_values).all():
            raise ValueError(f"Task {spec['task_id']} has non-finite TFT features")
        frames.append(frame)
    return frames


def _load_atr_scaler(data_path: Path, features: list[str]) -> dict[str, float]:
    state_path = data_path.with_name("preprocessor_state.json")
    if not state_path.is_file():
        raise ValueError(
            "Validation P&L requires label_atr_14 or the dataset "
            f"preprocessor state: {state_path}"
        )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    columns = state.get("columns", [])
    if "atr_14" not in columns or "atr_14" not in features:
        raise ValueError("Cannot recover raw ATR: atr_14 is absent from scaler metadata")
    feature_index = features.index("atr_14")
    column_index = columns.index("atr_14")
    if feature_index != column_index:
        raise ValueError("Dataset feature order does not match the saved ATR scaler")
    try:
        median = float(state["median"][column_index])
        scale = float(state["scale"][column_index])
        clip = float(state["clip"])
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError("Saved preprocessor state has invalid ATR scaling data") from error
    if not np.isfinite([median, scale, clip]).all() or scale <= 0 or clip <= 0:
        raise ValueError("Saved preprocessor state has invalid ATR scaling values")
    return {"median": median, "scale": scale, "clip": clip}


def _recover_atr_ratio(
    scaled_atr: np.ndarray,
    replay_candidates: np.ndarray,
    scaler: dict[str, float],
    task_id: int,
) -> np.ndarray:
    clipped = np.isclose(
        np.abs(scaled_atr),
        scaler["clip"],
        rtol=0.0,
        atol=1e-6,
    )
    if (clipped & replay_candidates).any():
        raise ValueError(
            "The prepared ATR feature is clipped, so raw ATR cannot be "
            "recovered exactly; rebuild the dataset to save label_atr_14"
        )
    ratio = scaled_atr * scaler["scale"] + scaler["median"]
    if (
        not np.isfinite(ratio[replay_candidates]).all()
        or (ratio[replay_candidates] <= 0).any()
    ):
        raise ValueError(f"Task {task_id} has invalid recovered ATR values")
    return ratio


def _validate_ddgda_artifact(
    weights_path: Path,
    target: str,
    row_count: int,
    train_windows: list[dict[str, int]],
    tune_windows: list[dict[str, int]],
    validation_windows: list[dict[str, int]],
    heldout_windows: list[dict[str, int]],
) -> dict[str, Any]:
    manifest_path = weights_path.with_name("manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"DDG-DA weight manifest is required: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "target": target,
        "dataset_rows": row_count,
        "meta_train_task_count": len(train_windows),
        "meta_tune_task_count": len(tune_windows),
        "meta_validation_task_count": len(validation_windows) + len(heldout_windows),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"DDG-DA weight manifest {key}={manifest.get(key)!r}, "
                f"expected {value!r}"
            )
    expected_ids = {
        "meta_train_task_ids": [window["task_id"] for window in train_windows],
        "meta_tune_task_ids": [window["task_id"] for window in tune_windows],
        "meta_validation_task_ids": [
            window["task_id"]
            for window in validation_windows + heldout_windows
        ],
    }
    for key, value in expected_ids.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"DDG-DA weight manifest {key} is missing or does not match "
                "the dataset task split"
            )
    return manifest


def _class_frequency_baseline(
    train_frames: list[pd.DataFrame],
    encoder_length: int,
) -> np.ndarray:
    labels = np.concatenate([
        frame.loc[
            frame["time_idx"].ge(encoder_length)
            & frame["sample_weight"].gt(0),
            "target_class",
        ].to_numpy(dtype=np.int64)
        for frame in train_frames
    ])
    counts = np.bincount(labels, minlength=3).astype(np.float64)
    if counts.sum() == 0:
        raise ValueError("Training windows contain no valid labels for the baseline")
    return (counts + 1.0) / (counts.sum() + len(counts))


def _dataset_kwargs(
    features: list[str],
    encoder_length: int,
    weight_column: str,
    NaNLabelEncoder,
) -> dict[str, Any]:
    return {
        "time_idx": "time_idx",
        "target": "target_class",
        "group_ids": ["segment_id"],
        "max_encoder_length": encoder_length,
        "min_encoder_length": encoder_length,
        "max_prediction_length": 1,
        "min_prediction_length": 1,
        "time_varying_known_reals": features,
        "time_varying_unknown_reals": [],
        "add_relative_time_idx": True,
        "add_encoder_length": False,
        "target_normalizer": NaNLabelEncoder(add_nan=False),
        "categorical_encoders": {
            "segment_id": NaNLabelEncoder(add_nan=True),
        },
        "weight": weight_column,
        "allow_missing_timesteps": False,
        "randomize_length": False,
    }


def _make_evaluation_dataset(
    training_dataset,
    frames: list[pd.DataFrame],
    features: list[str],
):
    _, TimeSeriesDataSet, _, _ = _tft_components()
    evaluation_frames = [frame.copy() for frame in frames]
    for frame in evaluation_frames:
        frame.loc[:, "sample_weight"] = (
            frame["sample_weight"].to_numpy() > 0
        ).astype(np.float32)
    dataset_columns = [
        *features,
        "target_class",
        "sample_weight",
        "segment_id",
        "time_idx",
    ]
    frame = pd.concat(evaluation_frames, ignore_index=True)[dataset_columns]
    return TimeSeriesDataSet.from_dataset(
        training_dataset,
        frame,
        predict=False,
        stop_randomization=True,
    )


def _make_datasets(
    train_frames: list[pd.DataFrame],
    validation_frames: list[pd.DataFrame],
    features: list[str],
    encoder_length: int,
):
    _, TimeSeriesDataSet, NaNLabelEncoder, _ = _tft_components()

    ddg_train_frames = [frame.copy() for frame in train_frames]
    uniform_frames = [frame.copy() for frame in train_frames]
    for frame in uniform_frames:
        valid = frame["sample_weight"].to_numpy() > 0
        frame.loc[:, "sample_weight"] = valid.astype(np.float32)

    ddg_weights = np.concatenate([
        frame.loc[frame["sample_weight"].gt(0), "sample_weight"].to_numpy()
        for frame in ddg_train_frames
    ])
    if not np.isfinite(ddg_weights).all() or (ddg_weights <= 0).any():
        raise ValueError("DDG-DA weights must be finite and positive on valid training labels")
    ddg_mean = float(ddg_weights.mean())
    for frame in ddg_train_frames:
        frame.loc[:, "sample_weight"] = frame["sample_weight"] / ddg_mean

    kwargs = _dataset_kwargs(features, encoder_length, "sample_weight", NaNLabelEncoder)
    dataset_columns = [
        *features,
        "target_class",
        "sample_weight",
        "segment_id",
        "time_idx",
    ]
    ddg_dataset = TimeSeriesDataSet(
        pd.concat(ddg_train_frames, ignore_index=True)[dataset_columns],
        **kwargs,
    )
    uniform_dataset = TimeSeriesDataSet(
        pd.concat(uniform_frames, ignore_index=True)[dataset_columns],
        **kwargs,
    )
    ddg_validation = _make_evaluation_dataset(
        ddg_dataset, validation_frames, features,
    )
    uniform_validation = _make_evaluation_dataset(
        uniform_dataset, validation_frames, features,
    )
    task_datasets = [
        TimeSeriesDataSet.from_dataset(
            uniform_dataset, frame, predict=False, stop_randomization=True,
        )
        for frame in uniform_frames
    ]
    return (
        ddg_dataset,
        ddg_validation,
        uniform_dataset,
        uniform_validation,
        task_datasets,
        ddg_mean,
    )


def _global_index_lookup(frames: list[pd.DataFrame]) -> dict[tuple[str, int], int]:
    lookup = {}
    for frame in frames:
        for row in frame[["segment_id", "time_idx", "global_time_idx"]].itertuples(
            index=False,
        ):
            key = (str(row.segment_id), int(row.time_idx))
            if key in lookup:
                raise ValueError(f"Duplicate dataset sequence key: {key}")
            lookup[key] = int(row.global_time_idx)
    return lookup


def _make_tft(dataset, hidden_size: int, learning_rate: float):
    TemporalFusionTransformer, _, _, CrossEntropy = _tft_components()
    return TemporalFusionTransformer.from_dataset(
        dataset,
        hidden_size=hidden_size,
        attention_head_size=4,
        lstm_layers=1,
        dropout=0.1,
        output_size=3,
        loss=CrossEntropy(),
        learning_rate=learning_rate,
        log_interval=-1,
        reduce_on_plateau_patience=4,
    )


def _move_batch(batch, device: torch.device):
    x, y = batch
    x = {name: value.to(device) for name, value in x.items()}
    if isinstance(y[0], list):
        target = [part.to(device) for part in y[0]]
    else:
        target = y[0].to(device)
    weights = None if y[1] is None else y[1].to(device)
    return x, (target, weights)


def _load_validation_quotes(
    ticks_root: Path,
    validation_frames: list[pd.DataFrame],
    timestamps: pd.DatetimeIndex,
    *,
    encoder_length: int,
    horizon_bars: int,
) -> dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    import pyarrow.parquet as pq

    intervals = []
    for frame in validation_frames:
        candidates = frame.loc[
            frame["time_idx"].ge(encoder_length) & frame["sample_weight"].gt(0),
            "global_time_idx",
        ].to_numpy(dtype=np.int64)
        if not len(candidates):
            continue
        start_idx = int(candidates.min())
        stop_idx = int(candidates.max()) + horizon_bars
        if stop_idx >= len(timestamps):
            raise ValueError("Validation labels extend beyond available M1 timestamps")
        start = timestamps[start_idx].floor("min")
        stop = timestamps[stop_idx].floor("min") + pd.Timedelta(minutes=1)
        intervals.append((start, stop))
    if not intervals:
        raise ValueError("Validation segments contain no usable labels for P&L replay")

    merged_intervals = []
    for start, stop in sorted(intervals):
        if merged_intervals and start <= merged_intervals[-1][1]:
            merged_intervals[-1] = (
                merged_intervals[-1][0],
                max(merged_intervals[-1][1], stop),
            )
        else:
            merged_intervals.append((start, stop))

    tick_frames = []
    for start, stop in merged_intervals:
        cursor = start
        while cursor < stop:
            year_stop = min(
                stop,
                pd.Timestamp(cursor.year + 1, 1, 1, tz="UTC"),
            )
            path = ticks_root / f"Exness_XAUUSD_{cursor.year}.parquet"
            if not path.is_file():
                matches = list(ticks_root.rglob(path.name))
                if len(matches) != 1:
                    if not matches:
                        raise FileNotFoundError(
                            f"Quote file required for P&L is missing: {path}"
                        )
                    raise ValueError(
                        f"Multiple quote files match {path.name} under {ticks_root}"
                    )
                path = matches[0]
            table = pq.read_table(
                path,
                columns=["timestamp", "bid_price", "ask_price"],
                filters=[
                    ("timestamp", ">=", cursor),
                    ("timestamp", "<", year_stop),
                ],
            )
            if table.num_rows:
                tick_frames.append(table.to_pandas())
            cursor = year_stop

    if not tick_frames:
        raise ValueError("No train-period quotes found for validation P&L intervals")
    ticks = pd.concat(tick_frames, ignore_index=True)
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True, errors="coerce")
    ticks["bid_price"] = pd.to_numeric(ticks["bid_price"], errors="coerce")
    ticks["ask_price"] = pd.to_numeric(ticks["ask_price"], errors="coerce")
    valid_quotes = (
        ticks["timestamp"].notna()
        & np.isfinite(ticks["bid_price"])
        & np.isfinite(ticks["ask_price"])
        & (ticks["bid_price"] > 0)
        & (ticks["ask_price"] >= ticks["bid_price"])
    )
    if not valid_quotes.all():
        raise ValueError("Train-period quotes contain invalid bid/ask values")
    ticks.sort_values("timestamp", kind="stable", inplace=True)
    ticks["minute"] = ticks["timestamp"].dt.floor("min")
    quote_minutes = {}
    for minute, group in ticks.groupby("minute", sort=True):
        quote_minutes[minute] = (
            group["timestamp"].astype("int64").to_numpy(),
            group["bid_price"].to_numpy(dtype=np.float64),
            group["ask_price"].to_numpy(dtype=np.float64),
        )
    return quote_minutes


def _build_validation_trade_outcomes(
    validation_frames: list[pd.DataFrame],
    timestamps: pd.DatetimeIndex,
    quote_minutes: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    target: str,
    encoder_length: int,
    horizon_bars: int,
    profit_atr: float,
    stop_atr: float,
) -> dict[int, tuple[int, int, float]]:
    direction = 1.0 if target == "buy_target_label" else -1.0
    outcomes = {}
    for frame in validation_frames:
        candidates = frame.loc[
            frame["time_idx"].ge(encoder_length) & frame["sample_weight"].gt(0)
        ]
        for row in candidates.itertuples(index=False):
            global_idx = int(row.global_time_idx)
            if global_idx + horizon_bars >= len(timestamps):
                raise ValueError("Usable validation row has no complete trade horizon")
            signal_minute = timestamps[global_idx].floor("min")
            entry_idx = global_idx + 1
            entry_minute = timestamps[entry_idx].floor("min")
            signal_quotes = quote_minutes.get(signal_minute)
            entry_quotes = quote_minutes.get(entry_minute)
            if signal_quotes is None or entry_quotes is None:
                raise ValueError(
                    f"Missing validation quotes near M1 time index {global_idx}"
                )

            signal_close = (signal_quotes[1][-1] + signal_quotes[2][-1]) / 2.0
            if hasattr(row, "raw_atr_price"):
                atr = float(row.raw_atr_price)
            else:
                atr = float(row.raw_atr_ratio) * signal_close
            if not np.isfinite(atr) or atr <= 0:
                raise ValueError(f"Invalid signal ATR at M1 time index {global_idx}")
            entry_bid, entry_ask = entry_quotes[1][0], entry_quotes[2][0]
            entry_mid = (entry_bid + entry_ask) / 2.0
            entry_fill = entry_ask if direction > 0 else entry_bid
            target_price = entry_mid + direction * profit_atr * atr
            stop_price = entry_mid - direction * stop_atr * atr

            exit_time_ns = None
            exit_fill = None
            for future_idx in range(entry_idx, global_idx + horizon_bars + 1):
                minute = timestamps[future_idx].floor("min")
                quotes = quote_minutes.get(minute)
                if quotes is None:
                    raise ValueError(
                        f"Missing validation quotes for M1 time index {future_idx}"
                    )
                tick_times, bids, asks = quotes
                executable = bids if direction > 0 else asks
                barrier_hit = (
                    (executable >= target_price)
                    if direction > 0
                    else (executable <= target_price)
                ) | (
                    (executable <= stop_price)
                    if direction > 0
                    else (executable >= stop_price)
                )
                hit_indices = np.flatnonzero(barrier_hit)
                if len(hit_indices):
                    hit_idx = int(hit_indices[0])
                    exit_time_ns = int(tick_times[hit_idx])
                    exit_fill = float(executable[hit_idx])
                    break

            if exit_time_ns is None:
                final_minute = timestamps[global_idx + horizon_bars].floor("min")
                final_quotes = quote_minutes.get(final_minute)
                if final_quotes is None:
                    raise ValueError(
                        f"Missing timeout quote for M1 time index "
                        f"{global_idx + horizon_bars}"
                    )
                exit_time_ns = int(final_quotes[0][-1])
                exit_fill = float(
                    final_quotes[1][-1] if direction > 0 else final_quotes[2][-1]
                )

            if global_idx in outcomes:
                raise ValueError(f"Duplicate validation outcome at row {global_idx}")
            outcomes[global_idx] = (
                int(entry_quotes[0][0]),
                exit_time_ns,
                direction * (exit_fill - entry_fill),
            )
    return outcomes


def _validation_pnl_metrics(
    global_indices: np.ndarray,
    probabilities: np.ndarray,
    trade_outcomes: dict[int, tuple[int, int, float]],
) -> dict[str, Any]:
    order = np.argsort(global_indices, kind="stable")
    last_exit_ns = None
    pnl_values = []
    predicted_profit_signals = 0
    skipped_overlapping_signals = 0
    for index in order:
        if int(probabilities[index].argmax()) != 2:
            continue
        global_idx = int(global_indices[index])
        try:
            entry_ns, exit_ns, pnl = trade_outcomes[global_idx]
        except KeyError as error:
            raise ValueError(
                f"Missing validation quote outcome for predicted trade row {global_idx}"
            ) from error
        predicted_profit_signals += 1
        if last_exit_ns is not None and entry_ns <= last_exit_ns:
            skipped_overlapping_signals += 1
            continue
        pnl_values.append(pnl)
        last_exit_ns = exit_ns

    pnl_array = np.asarray(pnl_values, dtype=np.float64)
    wins = pnl_array[pnl_array > 0]
    losses = pnl_array[pnl_array < 0]
    equity = np.cumsum(pnl_array)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], equity)))
    drawdown = peaks[1:] - equity
    return {
        "trade_count": int(len(pnl_array)),
        "predicted_profit_signals": predicted_profit_signals,
        "overlapping_signals_skipped": skipped_overlapping_signals,
        "gross_pnl_quote_units_per_oz": float(pnl_array.sum()),
        "average_pnl_quote_units_per_trade": (
            float(pnl_array.mean()) if len(pnl_array) else 0.0
        ),
        "win_rate": float((pnl_array > 0).mean()) if len(pnl_array) else 0.0,
        "gross_profit_factor": (
            float(wins.sum() / abs(losses.sum())) if len(losses) else None
        ),
        "max_drawdown_quote_units_per_oz": (
            float(drawdown.max()) if len(drawdown) else 0.0
        ),
        "cost_basis": "bid/ask spread included; commission and slippage excluded",
    }


def _evaluate(
    model,
    dataset,
    batch_size: int,
    device: torch.device,
    global_index_lookup: dict[tuple[str, int], int],
    baseline_probabilities: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    loader = dataset.to_dataloader(
        train=False,
        batch_size=batch_size,
        num_workers=0,
    )
    labels, probabilities, global_indices = [], [], []
    decoded_index = dataset.decoded_index
    sequence_offset = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x, y = _move_batch(batch, device)
            prediction = model(x)["prediction"][:, 0, :]
            target = y[0][:, 0].long()
            valid = y[1][:, 0] > 0
            batch_size_actual = len(target)
            decoded = decoded_index.iloc[
                sequence_offset:sequence_offset + batch_size_actual
            ]
            decoder_time_idx = x["decoder_time_idx"][:, 0].cpu().numpy()
            decoded_time_idx = decoded["time_idx_first_prediction"].to_numpy(dtype=np.int64)
            if not np.array_equal(decoder_time_idx, decoded_time_idx):
                raise RuntimeError("Validation batch order differs from decoded dataset index")
            batch_global_indices = np.asarray([
                global_index_lookup[(str(segment_id), int(time_idx))]
                for segment_id, time_idx in zip(
                    decoded["segment_id"],
                    decoded_time_idx,
                )
            ], dtype=np.int64)
            sequence_offset += batch_size_actual
            if valid.any():
                labels.append(target[valid].cpu().numpy())
                probabilities.append(
                    torch.softmax(prediction[valid], dim=-1).cpu().numpy()
                )
                global_indices.append(batch_global_indices[valid.cpu().numpy()])
    if not labels:
        raise ValueError("Validation dataset has no valid labels")
    if sequence_offset != len(decoded_index):
        raise RuntimeError("Validation loader did not cover every decoded sequence")
    actual = np.concatenate(labels)
    probs = np.concatenate(probabilities)
    valid_global_indices = np.concatenate(global_indices)
    predicted = probs.argmax(axis=1)
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (actual, predicted), 1)
    support = confusion.sum(axis=1)
    recall = np.divide(
        np.diag(confusion),
        support,
        out=np.zeros(3, dtype=np.float64),
        where=support > 0,
    )
    precision = np.divide(
        np.diag(confusion),
        confusion.sum(axis=0),
        out=np.zeros(3, dtype=np.float64),
        where=confusion.sum(axis=0) > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(3, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    clipped = np.clip(probs[np.arange(len(actual)), actual], 1e-12, 1.0)
    baseline_clipped = np.clip(baseline_probabilities[actual], 1e-12, 1.0)
    return {
        "rows": int(len(actual)),
        "log_loss": float(-np.log(clipped).mean()),
        "frequency_baseline_log_loss": float(-np.log(baseline_clipped).mean()),
        "frequency_baseline_accuracy": float(
            (actual == int(baseline_probabilities.argmax())).mean()
        ),
        "accuracy": float((predicted == actual).mean()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "class_support_stop_timeout_profit": support.tolist(),
        "confusion_matrix_actual_rows_predicted_columns": confusion.tolist(),
    }, probs, valid_global_indices


def _progress_log_steps(total_steps: int) -> set[int]:
    log_points = min(total_steps, TRAIN_LOG_POINTS_PER_EPOCH)
    return {
        (point * total_steps + log_points - 1) // log_points
        for point in range(1, log_points + 1)
    }


def _train_epoch(
    model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    progress_name: str,
    epoch: int,
    epochs: int,
) -> float:
    model.train()
    weighted_loss_sum = 0.0
    effective_weight_sum = 0.0
    total_steps = len(loader)
    log_steps = _progress_log_steps(total_steps)
    for step, batch in enumerate(loader, start=1):
        x, y = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)["prediction"]
        loss = _masked_cross_entropy(prediction, y)
        if loss is None:
            if step in log_steps:
                print(
                    f"{progress_name} epoch {epoch}/{epochs} step "
                    f"{step}/{total_steps}: no valid labels, skipped",
                    flush=True,
                )
            continue
        if not torch.isfinite(loss):
            raise ValueError("TFT training produced a non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        batch_loss = float(loss.detach().item())
        weight_sum = float(y[1].sum().item())
        weighted_loss_sum += batch_loss * weight_sum
        effective_weight_sum += weight_sum
        if step in log_steps:
            print(
                f"{progress_name} epoch {epoch}/{epochs} step "
                f"{step}/{total_steps}: train_cross_entropy={batch_loss:.4f}",
                flush=True,
            )
    if effective_weight_sum <= 0:
        raise ValueError("TFT training loader produced no valid weighted labels")
    return weighted_loss_sum / effective_weight_sum


def _reptile_meta_train(
    model,
    task_datasets,
    *,
    iterations: int,
    inner_steps: int,
    batch_size: int,
    inner_learning_rate: float,
    meta_step: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    if iterations < 1 or inner_steps < 1 or not 0 < meta_step <= 1:
        raise ValueError("Reptile iterations, inner steps, and meta step are invalid")
    generators = [
        dataset.to_dataloader(
            train=True,
            batch_size=batch_size,
            num_workers=0,
        )
        for dataset in task_datasets
    ]
    iterators = [iter(loader) for loader in generators]
    rng = np.random.default_rng(seed)
    selected_tasks = []
    starting_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]
    model.to(device)
    model.train()
    for iteration in range(1, iterations + 1):
        task_idx = int(rng.integers(0, len(generators)))
        selected_tasks.append(task_idx)
        fast_model = copy.deepcopy(model)
        optimizer = torch.optim.Adam(fast_model.parameters(), lr=inner_learning_rate)
        fast_model.train()
        adapted_steps = 0
        for _ in range(inner_steps):
            try:
                batch = next(iterators[task_idx])
            except StopIteration:
                iterators[task_idx] = iter(generators[task_idx])
                batch = next(iterators[task_idx])
            x, y = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = _masked_cross_entropy(fast_model(x)["prediction"], y)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise ValueError("Reptile inner adaptation produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_model.parameters(), max_norm=1.0)
            optimizer.step()
            adapted_steps += 1
        if adapted_steps == 0:
            raise ValueError(
                f"Reptile task {task_idx} produced no valid weighted adaptation steps"
            )
        with torch.no_grad():
            for meta_parameter, adapted_parameter in zip(
                model.parameters(), fast_model.parameters()
            ):
                meta_parameter.add_(
                    adapted_parameter - meta_parameter,
                    alpha=meta_step,
                )
        del fast_model, optimizer
        if iteration % REPTILE_PROGRESS_INTERVAL == 0 or iteration == iterations:
            print(
                f"Reptile meta-training iteration {iteration}/{iterations}",
                flush=True,
            )
    model.train()
    delta_squared = sum(
        torch.sum((parameter.detach().cpu() - initial).square()).item()
        for parameter, initial in zip(model.parameters(), starting_parameters)
    )
    initial_squared = sum(
        torch.sum(initial.square()).item()
        for initial in starting_parameters
    )
    return {
        "iterations": iterations,
        "inner_steps": inner_steps,
        "inner_learning_rate": inner_learning_rate,
        "meta_step": meta_step,
        "task_count": len(task_datasets),
        "sampled_task_count": len(set(selected_tasks)),
        "parameter_delta_l2": float(np.sqrt(delta_squared)),
        "relative_parameter_delta_l2": float(
            np.sqrt(delta_squared) / max(np.sqrt(initial_squared), 1e-12)
        ),
    }


def _fit_model(
    model,
    train_dataset,
    validation_dataset,
    *,
    progress_name: str,
    global_index_lookup: dict[tuple[str, int], int],
    trade_outcomes: dict[int, tuple[int, int, float]],
    baseline_probabilities: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], int]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loader = train_dataset.to_dataloader(
        train=True, batch_size=batch_size, num_workers=0,
    )
    best_loss = float("inf")
    best_state = None
    best_metrics = None
    best_epoch = 0
    history = []
    model.to(device)
    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            progress_name=progress_name,
            epoch=epoch,
            epochs=epochs,
        )
        metrics, probabilities, global_indices = _evaluate(
            model,
            validation_dataset,
            batch_size,
            device,
            global_index_lookup,
            baseline_probabilities,
        )
        validation_pnl = _validation_pnl_metrics(
            global_indices,
            probabilities,
            trade_outcomes,
        )
        metrics["validation_pnl"] = validation_pnl
        record = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(record)
        print(
            f"{progress_name} epoch {epoch}/{epochs}: "
            f"train_cross_entropy={train_loss:.4f}, "
            f"validation_log_loss={metrics['log_loss']:.4f}, "
            f"frequency_baseline_log_loss="
            f"{metrics['frequency_baseline_log_loss']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"validation_gross_pnl="
            f"{validation_pnl['gross_pnl_quote_units_per_oz']:.4f} "
            f"quote-units/oz, trades={validation_pnl['trade_count']}",
            flush=True,
        )
        if metrics["log_loss"] < best_loss:
            best_loss = metrics["log_loss"]
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_metrics = metrics
            best_epoch = epoch
    if best_state is None or best_metrics is None:
        raise RuntimeError("TFT training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    return best_state, {
        "best_epoch": best_epoch,
        "best_validation": best_metrics,
        "history": history,
    }, best_epoch


def run_training(
    data_path: Path,
    tasks_path: Path,
    ddgda_weights_path: Path,
    output_dir: Path,
    target: str,
    *,
    encoder_length: int = DEFAULT_ENCODER_LENGTH,
    rows_per_task: int = DEFAULT_ROWS_PER_TASK,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    reptile_iterations: int = DEFAULT_REPTILE_ITERATIONS,
    reptile_inner_steps: int = DEFAULT_REPTILE_INNER_STEPS,
    learning_rate: float = 1e-3,
    reptile_meta_step: float = DEFAULT_REPTILE_META_STEP,
    seed: int = 43,
    seeds: tuple[int, ...] | None = None,
    ticks_root: Path = PROJECT_ROOT / "dataset" / "train",
) -> dict[str, Any]:
    if target not in {"buy_target_label", "sell_target_label"}:
        raise ValueError(f"Unsupported target: {target}")
    for path, option in (
        (data_path, "--data"),
        (tasks_path, "--tasks"),
        (ddgda_weights_path, "--ddgda-weights"),
    ):
        if not path.is_file():
            raise ValueError(f"{option} file does not exist: {path}")
    if min(encoder_length, rows_per_task, hidden_size, batch_size, epochs) < 1:
        raise ValueError("Encoder, sampling, model, batch, and epoch values must be positive")
    if reptile_iterations < 1 or reptile_inner_steps < 1:
        raise ValueError("Reptile iteration and inner-step counts must be positive")
    selected_seeds = tuple(seeds) if seeds is not None else (seed,)
    if not selected_seeds or len(selected_seeds) != len(set(selected_seeds)):
        raise ValueError("Training seeds must be non-empty and unique")

    manifest_path = data_path.with_name("manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"Dataset manifest not found beside --data: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("base_timeframe") != "M1":
        raise ValueError("TFT input must be an M1 dataset from dataset_builder.py")
    features = manifest.get("feature_names")
    row_count = int(manifest.get("row_count", -1))
    if not isinstance(features, list) or not features:
        raise ValueError("Dataset manifest must define feature_names")
    if not all(isinstance(feature, str) for feature in features):
        raise ValueError("Dataset feature_names must contain only strings")
    label_contract = manifest.get("label_contract", {})
    horizon_bars = int(label_contract.get("horizon_bars", 0))
    profit_atr = float(label_contract.get("profit_atr", 0))
    stop_atr = float(label_contract.get("stop_atr", 0))
    if horizon_bars < 1 or profit_atr <= 0 or stop_atr <= 0:
        raise ValueError("Dataset manifest has an invalid triple-barrier contract")
    purge_bars = validate_label_purge(manifest)
    task_frame = pd.read_parquet(tasks_path)
    windows = validate_m1_tasks(
        task_frame,
        row_count,
        purge_bars=purge_bars,
    )
    (
        train_windows,
        ddg_tune_windows,
        validation_windows,
        heldout_windows,
    ) = make_task_splits(windows)
    _validate_ddgda_artifact(
        ddgda_weights_path,
        target,
        row_count,
        train_windows,
        ddg_tune_windows,
        validation_windows,
        heldout_windows,
    )
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(data_path)
    has_raw_atr = "label_atr_14" in parquet.schema_arrow.names
    atr_scaler = None if has_raw_atr else _load_atr_scaler(data_path, features)
    timestamps = pd.DatetimeIndex(pd.to_datetime(
        pq.read_table(data_path, columns=["timestamp"])["timestamp"].to_pandas(),
        utc=True,
    ))
    if (
        len(timestamps) != row_count
        or timestamps.isna().any()
        or not timestamps.is_monotonic_increasing
        or timestamps.has_duplicates
    ):
        raise ValueError("Dataset timestamps must be valid, increasing, and match the manifest")

    weight_frame = pd.read_parquet(ddgda_weights_path, columns=["time_idx", "sample_weight"])
    weight_indices = weight_frame["time_idx"].to_numpy(dtype=np.int64)
    weight_values = weight_frame["sample_weight"].to_numpy(dtype=np.float32)
    if (
        len(weight_indices) != len(np.unique(weight_indices))
        or (weight_indices < 0).any()
        or (weight_indices >= row_count).any()
        or not np.isfinite(weight_values).all()
        or (weight_values <= 0).any()
    ):
        raise ValueError("DDG-DA weight file contains invalid or duplicate rows")
    weight_by_idx = np.full(row_count, np.nan, dtype=np.float32)
    weight_by_idx[weight_indices] = weight_values

    train_specs = _segment_specs(train_windows, "train", rows_per_task, encoder_length)
    validation_specs = _segment_specs(
        validation_windows,
        "validation",
        rows_per_task,
        encoder_length,
    )
    heldout_specs = _segment_specs(
        heldout_windows,
        "validation",
        rows_per_task,
        encoder_length,
    )
    train_frames = load_segment_frames(
        data_path,
        features,
        target,
        target.replace("_target_label", "_label_mask"),
        weight_by_idx,
        train_specs,
    )
    validation_frames = load_segment_frames(
        data_path,
        features,
        target,
        target.replace("_target_label", "_label_mask"),
        weight_by_idx,
        validation_specs,
        include_raw_atr=True,
        atr_scaler=atr_scaler,
    )
    heldout_frames = load_segment_frames(
        data_path,
        features,
        target,
        target.replace("_target_label", "_label_mask"),
        weight_by_idx,
        heldout_specs,
        include_raw_atr=True,
        atr_scaler=atr_scaler,
    )
    del weight_frame, weight_indices, weight_values, weight_by_idx
    global_index_lookup = _global_index_lookup(validation_frames)
    heldout_index_lookup = _global_index_lookup(heldout_frames)
    quote_minutes = _load_validation_quotes(
        ticks_root,
        validation_frames + heldout_frames,
        timestamps,
        encoder_length=encoder_length,
        horizon_bars=horizon_bars,
    )
    trade_outcomes = _build_validation_trade_outcomes(
        validation_frames,
        timestamps,
        quote_minutes,
        target=target,
        encoder_length=encoder_length,
        horizon_bars=horizon_bars,
        profit_atr=profit_atr,
        stop_atr=stop_atr,
    )
    heldout_trade_outcomes = _build_validation_trade_outcomes(
        heldout_frames,
        timestamps,
        quote_minutes,
        target=target,
        encoder_length=encoder_length,
        horizon_bars=horizon_bars,
        profit_atr=profit_atr,
        stop_atr=stop_atr,
    )

    for frame in train_frames:
        target_rows = frame["global_time_idx"].ge(
            frame["global_time_idx"].min() + encoder_length
        )
        valid = frame.loc[target_rows, "sample_weight"].gt(0)
        if not valid.any():
            raise ValueError(f"{frame['segment_id'].iloc[0]} has no valid training labels")
        if not np.isfinite(frame.loc[target_rows & frame["sample_weight"].gt(0), "sample_weight"]).all():
            raise ValueError("DDG-DA weights are non-finite in selected training windows")

    (
        ddg_train_dataset,
        ddg_validation_dataset,
        reptile_train_dataset,
        reptile_validation_dataset,
        reptile_task_datasets,
        ddg_weight_mean,
    ) = _make_datasets(train_frames, validation_frames, features, encoder_length)
    heldout_dataset = _make_evaluation_dataset(
        ddg_train_dataset,
        heldout_frames,
        features,
    )
    baseline_probabilities = _class_frequency_baseline(
        train_frames,
        encoder_length,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = {
        "encoder_length": encoder_length,
        "prediction_length": 1,
        "hidden_size": hidden_size,
        "attention_head_size": 4,
        "lstm_layers": 1,
        "dropout": 0.1,
        "output_size": 3,
        "learning_rate": learning_rate,
        "features": features,
        "class_to_label": CLASS_TO_LABEL,
        "training_loss": (
            "multiclass cross-entropy, normalized by the sum of positive "
            "sample weights; no class reweighting"
        ),
        "feature_timing": (
            "features through the just-closed signal bar are decoder-known; "
            "the label enters at the next M1 bar open"
        ),
        "validation_pnl": {
            "trade_rule": "predicted argmax class is profit (+1)",
            "position_rule": "one open position at a time per directional model",
            "entry": "next M1 bar first quote; ask for buy, bid for sell",
            "exit": (
                "first bid/ask quote reaching the ATR barrier; otherwise the "
                "last quote of the label horizon"
            ),
            "cost_basis": (
                "bid/ask spread included; commission and slippage excluded"
            ),
            "units": "XAUUSD quote-price units per ounce",
            "checkpoint_selection": "validation log loss, not P&L",
            "source": "training-period validation task slices and dataset/train quotes",
        },
    }

    run_dir = output_dir / (
        f"{target}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    all_models: dict[str, Any] = {}
    artifacts: dict[str, str] = {}
    for run_seed in selected_seeds:
        torch.manual_seed(run_seed)
        initial_model = _make_tft(
            reptile_train_dataset,
            hidden_size,
            learning_rate,
        )
        random_initialization = {
            name: value.detach().cpu().clone()
            for name, value in initial_model.state_dict().items()
        }

        reptile_model = copy.deepcopy(initial_model)
        torch.manual_seed(run_seed)
        reptile_details = _reptile_meta_train(
            reptile_model,
            reptile_task_datasets,
            iterations=reptile_iterations,
            inner_steps=reptile_inner_steps,
            batch_size=batch_size,
            inner_learning_rate=learning_rate,
            meta_step=reptile_meta_step,
            device=device,
            seed=run_seed,
        )
        reptile_initialization = {
            name: value.detach().cpu().clone()
            for name, value in reptile_model.state_dict().items()
        }
        initializations = {
            "random": random_initialization,
            "reptile": reptile_initialization,
        }
        fit_by_weighting = {
            "uniform": (reptile_train_dataset, reptile_validation_dataset),
            "ddgda": (ddg_train_dataset, ddg_validation_dataset),
        }
        seed_models: dict[str, Any] = {}
        for initialization_name, initialization_state in initializations.items():
            for weighting_name, (train_dataset, validation_dataset) in fit_by_weighting.items():
                arm_name = f"{initialization_name}_{weighting_name}"
                model = copy.deepcopy(initial_model)
                model.load_state_dict(initialization_state)
                torch.manual_seed(run_seed)
                fit_state, fit_details, _ = _fit_model(
                    model,
                    train_dataset,
                    validation_dataset,
                    progress_name=f"{arm_name} seed {run_seed}",
                    global_index_lookup=global_index_lookup,
                    trade_outcomes=trade_outcomes,
                    baseline_probabilities=baseline_probabilities,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    device=device,
                )
                heldout_metrics, heldout_probabilities, heldout_indices = _evaluate(
                    model,
                    heldout_dataset,
                    batch_size,
                    device,
                    heldout_index_lookup,
                    baseline_probabilities,
                )
                heldout_metrics["pnl"] = _validation_pnl_metrics(
                    heldout_indices,
                    heldout_probabilities,
                    heldout_trade_outcomes,
                )
                seed_models[arm_name] = {
                    **fit_details,
                    "sample_weighting": weighting_name,
                    "initialization": initialization_name,
                    "heldout_evaluation": heldout_metrics,
                }
                artifact_name = f"tft_{arm_name}_seed{run_seed}.pt"
                artifact_path = run_dir / artifact_name
                torch.save({
                    "state_dict": fit_state,
                    "initialization_state": (
                        initialization_state
                        if initialization_name == "reptile"
                        else None
                    ),
                    "meta_training": (
                        reptile_details if initialization_name == "reptile" else None
                    ),
                    "dataset_parameters": train_dataset.get_parameters(),
                    "model_config": model_config,
                    "initialization": initialization_name,
                    "sample_weighting": weighting_name,
                    "seed": run_seed,
                    "target": target,
                }, artifact_path)
                artifacts[f"{arm_name}_seed{run_seed}"] = str(artifact_path)
        all_models[str(run_seed)] = {
            "arms": seed_models,
            "reptile_meta_training": reptile_details,
        }

    result = {
        "status": "PASS",
        "instrument": "XAUUSD",
        "base_timeframe": "M1",
        "target": target,
        "input_feature_count": len(features),
        "input_features": features,
        "encoder_length_bars": encoder_length,
        "prediction_length_bars": 1,
        "output_classes": {
            "0": "stop barrier (-1)",
            "1": "timeout (0)",
            "2": "profit barrier (+1)",
        },
        "train_task_ids": [window["task_id"] for window in train_windows],
        "ddg_tune_task_ids_excluded": [
            window["task_id"] for window in ddg_tune_windows
        ],
        "validation_task_ids": [
            window["task_id"] for window in validation_windows
        ],
        "reserved_later_task_ids": [window["task_id"] for window in heldout_windows],
        "train_rows_per_task": rows_per_task,
        "validation_rows_per_task": rows_per_task,
        "training_seeds": list(selected_seeds),
        "comparison_design": (
            "2x2 factorial: random or Reptile initialization crossed with "
            "uniform or DDG-DA sample weighting; paired random seeds"
        ),
        "class_frequency_baseline_probabilities": baseline_probabilities.tolist(),
        "class_weights_used": False,
        "training_sequence_count": len(ddg_train_dataset),
        "validation_sequence_count": len(ddg_validation_dataset),
        "validation_pnl_source": "training-period validation slices only",
        "validation_pnl_cost_basis": (
            "bid/ask spread included; commission and slippage excluded"
        ),
        "usable_training_labels": int(sum(
            (
                frame["time_idx"].ge(encoder_length)
                & frame["sample_weight"].gt(0)
            ).sum()
            for frame in train_frames
        )),
        "usable_validation_labels": int(sum(
            (
                frame["time_idx"].ge(encoder_length)
                & frame["sample_weight"].gt(0)
            ).sum()
            for frame in validation_frames
        )),
        "models": all_models,
        "device": str(device),
        "ddgda_weight_manifest": str(
            ddgda_weights_path.with_name("manifest.json")
        ),
        "artifacts": artifacts,
        "evaluation_note": (
            "DDG-DA tuning tasks are excluded from TFT fitting and validation. "
            "Per-epoch validation P&L uses only later chronological training-period "
            "validation slices and dataset/train quotes. The later task holdout is "
            "evaluated once after checkpoint selection and is not used for fitting or "
            "selection. The 2025 and 2026 test files are not read."
        ),
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--ddgda-weights", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--target",
        required=True,
        choices=["buy_target_label", "sell_target_label"],
    )
    parser.add_argument("--encoder-length", type=int, default=DEFAULT_ENCODER_LENGTH)
    parser.add_argument("--rows-per-task", type=int, default=DEFAULT_ROWS_PER_TASK)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--reptile-iterations", type=int, default=DEFAULT_REPTILE_ITERATIONS)
    parser.add_argument("--reptile-inner-steps", type=int, default=DEFAULT_REPTILE_INNER_STEPS)
    parser.add_argument("--reptile-meta-step", type=float, default=DEFAULT_REPTILE_META_STEP)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--seed",
        type=int,
        help="Run a single seed instead of the default three-seed comparison",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Paired seeds for all four experimental arms (default: 43 44 45)",
    )
    parser.add_argument(
        "--ticks-root",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "train",
        help="Training-period bid/ask Parquet directory used for validation P&L",
    )
    args = parser.parse_args()
    tasks_path = args.tasks or args.data.with_name("tasks.parquet")
    if not args.data.is_file() or not tasks_path.is_file():
        parser.error("--data and --tasks must point to existing Parquet files")
    if args.epochs < 1 or args.reptile_iterations < 1 or args.reptile_inner_steps < 1:
        parser.error("Training and Reptile iteration counts must be positive")
    if args.seed is not None and args.seeds is not None:
        parser.error("Use either --seed or --seeds, not both")
    seeds = (
        tuple(args.seeds)
        if args.seeds is not None
        else (args.seed,) if args.seed is not None else (43, 44, 45)
    )
    result = run_training(
        args.data,
        tasks_path,
        args.ddgda_weights,
        args.output_dir,
        args.target,
        encoder_length=args.encoder_length,
        rows_per_task=args.rows_per_task,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        reptile_iterations=args.reptile_iterations,
        reptile_inner_steps=args.reptile_inner_steps,
        learning_rate=args.learning_rate,
        reptile_meta_step=args.reptile_meta_step,
        seeds=seeds,
        ticks_root=args.ticks_root,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
