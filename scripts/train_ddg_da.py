"""Train single-instrument M1 DDG-DA weights for the XAUUSD TFT dataset."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


INSTRUMENT = "XAUUSD"
BLOCK_COUNT = 16
CONTEXT_ROWS_PER_BLOCK = 1024
PROXY_ROWS_PER_BLOCK = 128
TEST_SAMPLE_ROWS = 2048
META_TRAIN_FRACTION = 0.7
META_TUNE_FRACTION = 0.1
PROXY_FEATURE_COUNT = 30


def validate_label_purge(manifest: dict[str, Any]) -> int:
    label_contract = manifest.get("label_contract", {})
    horizon_bars = int(label_contract.get("horizon_bars", 0))
    purge_bars = int(manifest.get("task_contract", {}).get("train_purge_bars", -1))
    if horizon_bars < 1 or purge_bars < horizon_bars:
        raise ValueError(
            "Dataset task purge must be at least the triple-barrier horizon "
            f"(horizon={horizon_bars}, purge={purge_bars})"
        )
    return purge_bars


def prepare_m1_arrays(
    data: pd.DataFrame,
    target: str,
    selected_features: list[str],
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate builder output and return timestamp, feature, label, and mask arrays."""
    if target not in {"buy_target_label", "sell_target_label"}:
        raise ValueError(f"Unsupported target: {target!r}")
    mask_name = target.replace("_target_label", "_label_mask")
    required = {"timestamp", "time_idx", target, mask_name, *selected_features}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"M1 dataset is missing required columns: {missing[:20]}")
    if not selected_features or len(selected_features) != len(set(selected_features)):
        raise ValueError("Selected proxy feature names must be non-empty and unique")

    timestamps = pd.DatetimeIndex(pd.to_datetime(data["timestamp"], utc=True, errors="coerce"))
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing or timestamps.has_duplicates:
        raise ValueError("M1 timestamps must be valid, strictly increasing, and unique")
    time_idx = pd.to_numeric(data["time_idx"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(time_idx).all() or not np.array_equal(time_idx, np.arange(len(data))):
        raise ValueError("time_idx must be contiguous and match the Parquet row order")

    features = data[selected_features].apply(pd.to_numeric, errors="coerce")
    feature_values = features.to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(feature_values).all():
        raise ValueError("Selected proxy features contain null or non-finite values")

    labels = pd.to_numeric(data[target], errors="coerce")
    mask_values = pd.to_numeric(data[mask_name], errors="coerce")
    if mask_values.isna().any() or not mask_values.isin([0, 1]).all():
        raise ValueError(f"{mask_name} must contain only 0/1 values")
    valid = mask_values.to_numpy(dtype=bool)
    label_values = labels.to_numpy(dtype=np.float32)
    if not np.isfinite(label_values[valid]).all():
        raise ValueError(f"{target} contains non-finite labels marked as usable")
    if not np.isin(label_values[valid], [-1.0, 0.0, 1.0]).all():
        raise ValueError(f"{target} must use the builder's -1/0/1 target encoding")
    if not valid.any():
        raise ValueError(f"{mask_name} contains no usable labels")
    return timestamps, feature_values, label_values, valid, time_idx.astype(np.int64)


def validate_m1_tasks(
    tasks: pd.DataFrame,
    row_count: int,
    purge_bars: int = 0,
) -> list[dict[str, int]]:
    """Validate the builder's exclusive-end M1 task windows."""
    if purge_bars < 0:
        raise ValueError("purge_bars cannot be negative")
    required = {
        "task_id", "train_start_idx", "train_stop_idx",
        "test_start_idx", "test_stop_idx",
    }
    missing = sorted(required - set(tasks.columns))
    if missing:
        raise ValueError(f"Task index is missing required columns: {missing}")
    if tasks.empty:
        raise ValueError("Task index contains no rolling tasks")

    windows = []
    previous_test_stop = -1
    for row in tasks.sort_values("task_id").to_dict("records"):
        window = {name: int(row[name]) for name in required}
        start = window["train_start_idx"]
        train_stop = window["train_stop_idx"]
        test_start = window["test_start_idx"]
        test_stop = window["test_stop_idx"]
        if not (0 <= start < train_stop <= test_start < test_stop <= row_count):
            raise ValueError(f"Invalid M1 task window: {window}")
        if test_start - train_stop < purge_bars:
            raise ValueError(
                f"Task {window['task_id']} violates the {purge_bars}-bar label-horizon purge"
            )
        if test_start < previous_test_stop:
            raise ValueError("M1 task test windows must be chronological and non-overlapping")
        previous_test_stop = test_stop
        windows.append(window)
    if len(windows) < 4:
        raise ValueError("DDG-DA needs at least four chronological tasks for train, tune, and validation")
    return windows


def select_proxy_features(
    data_path: Path,
    feature_names: list[str],
    target: str,
    first_train_start: int,
    first_train_stop: int,
    feature_count: int = PROXY_FEATURE_COUNT,
    sample_rows: int = 32768,
) -> list[str]:
    """Select proxy inputs by training-only absolute correlation using streamed Parquet batches."""
    import pyarrow.parquet as pq

    mask_name = target.replace("_target_label", "_label_mask")
    parquet = pq.ParquetFile(data_path)
    available = set(parquet.schema_arrow.names)
    required = set(feature_names) | {target, mask_name}
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"Dataset is missing manifest columns: {missing[:20]}")

    span = first_train_stop - first_train_start
    stride = max(1, math.ceil(span / sample_rows))
    sampled_x = []
    sampled_y = []
    offset = 0
    read_columns = [*feature_names, target, mask_name]
    for batch in parquet.iter_batches(batch_size=65536, columns=read_columns):
        batch_end = min(offset + batch.num_rows, first_train_stop)
        if offset >= first_train_stop:
            break
        first = offset + ((stride - offset % stride) % stride)
        global_rows = np.arange(first, batch_end, stride, dtype=np.int64)
        local_rows = global_rows - offset
        inside_train = global_rows >= first_train_start
        label = batch.column(batch.schema.get_field_index(target)).to_numpy(
            zero_copy_only=False
        )[local_rows]
        mask = batch.column(batch.schema.get_field_index(mask_name)).to_numpy(
            zero_copy_only=False
        )[local_rows]
        keep = inside_train & (mask == 1) & np.isfinite(label)
        if keep.any():
            feature_columns = [
                batch.column(batch.schema.get_field_index(name)).to_numpy(
                    zero_copy_only=False
                )[local_rows[keep]]
                for name in feature_names
            ]
            values = np.column_stack(feature_columns).astype(np.float32, copy=False)
            finite = np.isfinite(values).all(axis=1)
            if finite.any():
                sampled_x.append(values[finite])
                sampled_y.append(label[keep][finite].astype(np.float32, copy=False))
        offset += batch.num_rows
    if not sampled_x:
        raise ValueError("Could not sample finite labeled rows from the first training window")

    x = np.concatenate(sampled_x, axis=0).astype(np.float64, copy=False)
    y = np.concatenate(sampled_y).astype(np.float64, copy=False)
    x -= x.mean(axis=0)
    y -= y.mean()
    x_ss = np.einsum("ij,ij->j", x, x)
    y_ss = float(y @ y)
    denominator = np.sqrt(x_ss * y_ss)
    correlations = np.divide(
        np.abs(x.T @ y),
        denominator,
        out=np.zeros_like(x_ss),
        where=denominator > 0,
    )
    count = min(max(1, feature_count), len(feature_names))
    ranked = np.argsort(correlations, kind="stable")[::-1][:count]
    return [feature_names[int(index)] for index in ranked]


def _even_sample(indices: np.ndarray, limit: int) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    positions = np.linspace(0, len(indices) - 1, num=limit, dtype=np.int64)
    return indices[positions]


def _block_bounds(start: int, stop: int, block_count: int) -> list[tuple[int, int]]:
    return [
        (
            start + (stop - start) * block // block_count,
            start + (stop - start) * (block + 1) // block_count,
        )
        for block in range(block_count)
    ]


def _block_descriptor(
    features: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    start: int,
    stop: int,
    *,
    purge_bars: int,
    sample_limit: int,
    task_id: int,
) -> np.ndarray:
    history_stop = max(start, stop - purge_bars)
    rows = np.flatnonzero(valid[start:history_stop]) + start
    if not len(rows):
        raise ValueError(
            f"Task {task_id} has no resolved labels available for a causal block context"
        )
    selected = _even_sample(rows, sample_limit)
    block_x = features[selected]
    block_y = labels[selected]
    return np.concatenate((
        block_x.mean(axis=0),
        block_x.std(axis=0),
        np.asarray([block_y.mean(), block_y.std()], dtype=np.float32),
    ))


def _make_task_tensors(
    window: dict[str, int],
    features: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    *,
    block_count: int = BLOCK_COUNT,
    context_rows_per_block: int = CONTEXT_ROWS_PER_BLOCK,
    proxy_rows_per_block: int = PROXY_ROWS_PER_BLOCK,
    test_sample_rows: int = TEST_SAMPLE_ROWS,
    purge_bars: int = 0,
) -> dict[str, Any]:
    import torch

    context_rows = []
    train_rows = []
    train_blocks = []
    bounds = _block_bounds(
        window["train_start_idx"], window["train_stop_idx"], block_count
    )
    for block, (start, stop) in enumerate(bounds):
        usable = np.flatnonzero(valid[start:stop]) + start
        if not len(usable):
            raise ValueError(f"Task {window['task_id']} has a training block without valid labels")
        if block == 0:
            context_rows.append(
                np.zeros(features.shape[1] * 2 + 2, dtype=np.float32)
            )
        else:
            previous_start, previous_stop = bounds[block - 1]
            context_rows.append(_block_descriptor(
                features,
                labels,
                valid,
                previous_start,
                previous_stop,
                purge_bars=purge_bars,
                sample_limit=context_rows_per_block,
                task_id=window["task_id"],
            ))
        selected = _even_sample(usable, proxy_rows_per_block)
        train_rows.append(selected)
        train_blocks.append(np.full(len(selected), block, dtype=np.int64))

    train_indices = np.concatenate(train_rows)
    train_block_ids = np.concatenate(train_blocks)
    test_indices = np.flatnonzero(
        valid[window["test_start_idx"]:window["test_stop_idx"]]
    ) + window["test_start_idx"]
    test_indices = _even_sample(test_indices, test_sample_rows)
    if len(test_indices) == 0:
        raise ValueError(f"Task {window['task_id']} has no valid test labels")

    membership = np.zeros((len(train_indices), block_count), dtype=np.float32)
    membership[np.arange(len(train_indices)), train_block_ids] = 1.0
    train_x = torch.from_numpy(features[train_indices])
    test_x = torch.from_numpy(features[test_indices])
    return {
        "task_id": window["task_id"],
        "context": torch.from_numpy(np.asarray(context_rows, dtype=np.float32)),
        "train_x": torch.cat((
            train_x,
            torch.ones((len(train_x), 1), dtype=train_x.dtype),
        ), dim=1),
        "train_y": torch.from_numpy(labels[train_indices]),
        "membership": torch.from_numpy(membership),
        "test_x": torch.cat((
            test_x,
            torch.ones((len(test_x), 1), dtype=test_x.dtype),
        ), dim=1),
        "test_y": torch.from_numpy(labels[test_indices]),
    }


def _build_qlib_pred_net(context_size: int, ridge_alpha: float = 1e-2):
    """Extend Qlib's differentiable weighted-ridge proxy with an M1 block-weight net."""
    import torch
    from torch import nn
    from qlib.contrib.meta.data_selection.net import PredNet

    class M1PredNet(PredNet):
        def __init__(self) -> None:
            super().__init__(step=1, hist_step_n=1, alpha=ridge_alpha)
            self.twm = nn.Identity()
            self.weight_net = nn.Sequential(
                nn.Linear(context_size, 32),
                nn.Tanh(),
                nn.Linear(32, 1),
            )

        def block_weights(self, context):
            raw = self.block_scores(context)
            return raw / raw.mean()

        def block_scores(self, context):
            return 1.0 + 0.5 * torch.tanh(self.weight_net(context).squeeze(-1))

        def get_sample_weights(self, X, time_perf, time_belong, ignore_weight=False):
            if ignore_weight:
                return torch.ones(X.shape[0], dtype=X.dtype, device=X.device)
            return time_belong @ self.block_weights(time_perf)

    return M1PredNet()


def _predict_and_loss(model, task: dict[str, Any], *, ignore_weight: bool = False):
    import torch.nn.functional as functional

    predictions, weights = model(
        task["train_x"],
        task["train_y"],
        task["context"],
        task["membership"],
        task["test_x"],
        ignore_weight=ignore_weight,
    )
    return functional.mse_loss(predictions, task["test_y"]), weights


def _train_meta_model(
    tasks: list[dict[str, Any]],
    tune_tasks: list[dict[str, Any]],
    feature_count: int,
    epochs: int,
    seed: int,
):
    import torch

    torch.manual_seed(seed)
    model = _build_qlib_pred_net(context_size=feature_count * 2 + 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        for task in tasks:
            optimizer.zero_grad()
            loss, _ = _predict_and_loss(model, task)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite MSE while training meta-task {task['task_id']}")
            loss.backward()
            optimizer.step()
        tune_metrics = _evaluate_meta_model(model, tune_tasks)
        if tune_metrics["ddgda_mean_mse"] < best_loss:
            best_loss = tune_metrics["ddgda_mean_mse"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
    if best_state is None:
        raise RuntimeError("Meta-training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    return model, best_epoch


def _evaluate_meta_model(model, tasks: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    weighted_losses = []
    uniform_losses = []
    per_task = []
    model.eval()
    with torch.no_grad():
        for task in tasks:
            weighted_loss, _ = _predict_and_loss(model, task)
            uniform_loss, _ = _predict_and_loss(model, task, ignore_weight=True)
            weighted_value = float(weighted_loss.item())
            uniform_value = float(uniform_loss.item())
            if not np.isfinite([weighted_value, uniform_value]).all():
                raise ValueError(f"Non-finite validation MSE for task {task['task_id']}")
            weighted_losses.append(weighted_value)
            uniform_losses.append(uniform_value)
            per_task.append({
                "task_id": task["task_id"],
                "ddgda_mse": weighted_value,
                "uniform_mse": uniform_value,
            })
    return {
        "ddgda_mean_mse": float(np.mean(weighted_losses)),
        "uniform_mean_mse": float(np.mean(uniform_losses)),
        "tasks": per_task,
    }


def export_final_weights(
    model,
    timestamps: pd.DatetimeIndex,
    features: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    target: str,
    *,
    start_idx: int = 0,
    block_count: int = BLOCK_COUNT,
    purge_bars: int = 0,
) -> pd.DataFrame:
    import torch

    start, stop = start_idx, len(features)
    bounds = _block_bounds(start, stop, block_count)
    descriptors = []
    block_ids = np.full(len(features), -1, dtype=np.int16)
    for block, (block_start, block_stop) in enumerate(bounds):
        rows = np.flatnonzero(valid[block_start:block_stop]) + block_start
        if not len(rows):
            raise ValueError(f"Final training block {block} has no usable labels")
        if block == 0:
            descriptors.append(
                np.zeros(features.shape[1] * 2 + 2, dtype=np.float32)
            )
        else:
            previous_start, previous_stop = bounds[block - 1]
            descriptors.append(_block_descriptor(
                features,
                labels,
                valid,
                previous_start,
                previous_stop,
                purge_bars=purge_bars,
                sample_limit=CONTEXT_ROWS_PER_BLOCK,
                task_id=-1,
            ))
        block_ids[rows] = block

    model.eval()
    with torch.no_grad():
        context = torch.from_numpy(np.asarray(descriptors, dtype=np.float32))
        block_weights = model.block_scores(context).cpu().numpy()
    row_indices = np.flatnonzero(
        valid & (np.arange(len(valid)) >= start) & (np.arange(len(valid)) < stop)
    )
    sample_weights = block_weights[block_ids[row_indices]]
    if not np.isfinite(sample_weights).all() or (sample_weights <= 0).any():
        raise ValueError("DDG-DA generated invalid final sample weights")
    return pd.DataFrame({
        "timestamp": timestamps[row_indices],
        "time_idx": row_indices,
        "instrument": INSTRUMENT,
        target: labels[row_indices],
        "sample_weight": sample_weights.astype(np.float32),
        "weight_block": block_ids[row_indices],
    })


def run_training(
    data_path: Path,
    tasks_path: Path,
    output_dir: Path,
    target: str,
    *,
    epochs: int = 20,
    proxy_feature_count: int = PROXY_FEATURE_COUNT,
) -> dict[str, Any]:
    if not data_path.is_file() or data_path.suffix.lower() != ".parquet":
        raise ValueError("--data must point to a prepared M1 dataset Parquet")
    if not tasks_path.is_file() or tasks_path.suffix.lower() != ".parquet":
        raise ValueError("--tasks must point to the dataset builder's tasks.parquet")
    if epochs < 1 or proxy_feature_count < 1:
        raise ValueError("--epochs and --proxy-feature-count must be positive")

    manifest_path = data_path.with_name("manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"Dataset manifest not found beside --data: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("base_timeframe") != "M1":
        raise ValueError("DDG-DA input must be an M1 dataset produced by dataset_builder.py")
    feature_names = manifest.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError("Dataset manifest must define a non-empty feature_names list")

    task_frame = pd.read_parquet(tasks_path)
    row_count = int(manifest.get("row_count", -1))
    purge_bars = validate_label_purge(manifest)
    windows = validate_m1_tasks(task_frame, row_count, purge_bars=purge_bars)
    train_count = max(2, min(len(windows) - 2, int(len(windows) * META_TRAIN_FRACTION)))
    tune_count = max(
        1,
        min(len(windows) - train_count - 1, int(len(windows) * META_TUNE_FRACTION)),
    )
    validation_start = train_count + tune_count
    mask_name = target.replace("_target_label", "_label_mask")
    proxy_features = select_proxy_features(
        data_path,
        feature_names,
        target,
        windows[0]["train_start_idx"],
        windows[0]["train_stop_idx"],
        feature_count=proxy_feature_count,
    )

    columns = ["timestamp", "time_idx", target, mask_name, *proxy_features]
    frame = pd.read_parquet(data_path, columns=columns)
    timestamps, features, labels, valid, time_idx = prepare_m1_arrays(
        frame,
        target,
        proxy_features,
    )
    if len(frame) != row_count:
        raise ValueError(
            f"Dataset row count {len(frame)} differs from manifest row_count {row_count}"
        )
    if not np.array_equal(time_idx, np.arange(row_count, dtype=np.int64)):
        raise ValueError("M1 rows do not match the builder's zero-based row indices")
    del frame
    gc.collect()

    prepared_tasks = [
        _make_task_tensors(
            window,
            features,
            labels,
            valid,
            purge_bars=purge_bars,
        )
        for window in windows
    ]
    final_model, best_epoch = _train_meta_model(
        prepared_tasks[:train_count],
        prepared_tasks[train_count:validation_start],
        len(proxy_features),
        epochs,
        seed=43,
    )
    validation = _evaluate_meta_model(final_model, prepared_tasks[validation_start:])
    guidance = export_final_weights(
        final_model,
        timestamps,
        features,
        labels,
        valid,
        target,
        start_idx=windows[0]["train_start_idx"],
        purge_bars=purge_bars,
    )

    run_name = f"{target}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    weights_path = run_dir / "sample_weights.parquet"
    model_path = run_dir / "ddgda_meta_model.pt"
    guidance.to_parquet(weights_path, index=False)
    import qlib
    import torch

    torch.save({
        "state_dict": final_model.state_dict(),
        "target": target,
        "instrument": INSTRUMENT,
        "proxy_features": proxy_features,
        "block_count": BLOCK_COUNT,
    }, model_path)
    metadata = {
        "status": "PASS",
        "method": "single-instrument M1 DDG-DA with temporal block weights and held-out MSE",
        "instrument": INSTRUMENT,
        "base_timeframe": "M1",
        "target": target,
        "target_encoding": {"-1": "stop barrier", "0": "timeout", "1": "profit barrier"},
        "dataset_rows": row_count,
        "usable_label_rows": int(valid.sum()),
        "feature_count": len(feature_names),
        "proxy_feature_count": len(proxy_features),
        "proxy_intercept": True,
        "proxy_features": proxy_features,
        "qlib_version": qlib.__version__,
        "meta_train_task_count": train_count,
        "meta_tune_task_count": tune_count,
        "meta_validation_task_count": len(windows) - validation_start,
        "meta_train_task_ids": [
            window["task_id"] for window in windows[:train_count]
        ],
        "meta_tune_task_ids": [
            window["task_id"] for window in windows[train_count:validation_start]
        ],
        "meta_validation_task_ids": [
            window["task_id"] for window in windows[validation_start:]
        ],
        "meta_validation": validation,
        "best_epoch": best_epoch,
        "final_meta_fit_task_count": train_count,
        "epochs": epochs,
        "weight_blocks": BLOCK_COUNT,
        "causal_weight_context": (
            "Each block is weighted from the previous block's feature/label summary; "
            "the configured label-horizon purge is excluded. The first block uses "
            "a zero-history context."
        ),
        "final_weight_rows": len(guidance),
        "final_weight_mean": float(guidance["sample_weight"].mean()),
        "data_range_utc": [
            timestamps[0].isoformat(),
            timestamps[-1].isoformat(),
        ],
        "sample_weights_path": str(weights_path),
        "meta_model_path": str(model_path),
        "note": (
            "The DDG-DA proxy uses the top M1 train-window-correlated manifest features; "
            "the TFT should continue using the full manifest feature_names list. "
            "Weights are causal and must be normalized using only the downstream training "
            "partition before fitting a model."
        ),
    }
    (run_dir / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="M1 dataset.parquet from dataset_builder.py")
    parser.add_argument(
        "--tasks",
        type=Path,
        help="M1 tasks.parquet (defaults to tasks.parquet beside --data)",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--target",
        required=True,
        choices=["buy_target_label", "sell_target_label"],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--proxy-feature-count", type=int, default=PROXY_FEATURE_COUNT)
    args = parser.parse_args()
    tasks_path = args.tasks or args.data.with_name("tasks.parquet")
    result = run_training(
        args.data,
        tasks_path,
        args.output_dir,
        args.target,
        epochs=args.epochs,
        proxy_feature_count=args.proxy_feature_count,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
