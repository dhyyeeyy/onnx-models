"""Evaluate saved TFT checkpoints on the untouched 2025-2026 XAUUSD test set."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_tft_meta import (
    _build_validation_trade_outcomes,
    _evaluate,
    _load_validation_quotes,
    _make_tft,
    _validation_pnl_metrics,
)

DEFAULT_BATCH_ROWS = 32_768
DEFAULT_BATCH_SIZE = 256
TEST_START = pd.Timestamp("2025-01-01T00:00:00Z")
TEST_END = pd.Timestamp("2027-01-01T00:00:00Z")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _verify_test_inputs(
    test_data: Path,
    training_data: Path,
    model_dir: Path,
    target: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    test_manifest = _read_json(test_data.with_name("manifest.json"))
    training_manifest = _read_json(training_data.with_name("manifest.json"))
    run_manifest = _read_json(model_dir / "manifest.json")
    if run_manifest.get("target") != target:
        raise ValueError(f"Model run target must be {target}")
    features = training_manifest.get("feature_names")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(name, str) for name in features)
        or len(features) != len(set(features))
    ):
        raise ValueError("Training manifest must define unique feature names")
    if features != test_manifest.get("feature_names"):
        raise ValueError("Test dataset features do not match the training dataset")
    if run_manifest.get("input_features") != features:
        raise ValueError("Model run feature list does not match the training dataset")

    train_state = _read_json(training_data.with_name("preprocessor_state.json"))
    test_state = _read_json(test_data.with_name("preprocessor_state.json"))
    if train_state != test_state:
        raise ValueError(
            "Test dataset was not transformed with the exact training preprocessor state"
        )

    requested_start = pd.Timestamp(test_manifest.get("requested_start"))
    requested_end = pd.Timestamp(test_manifest.get("requested_end_exclusive"))
    if requested_start != TEST_START or requested_end != TEST_END:
        raise ValueError(
            "Test dataset must cover [2025-01-01, 2027-01-01) UTC exactly"
        )
    if test_manifest.get("preprocessing_fit") != "loaded saved training preprocessor state":
        raise ValueError("Test dataset manifest does not confirm reuse of training preprocessing")
    return test_manifest, training_manifest, run_manifest


def _class_metrics(
    confusion: np.ndarray,
    log_loss_sum: float,
    baseline_log_loss_sum: float,
) -> dict[str, Any]:
    rows = int(confusion.sum())
    if rows == 0:
        raise ValueError("The test dataset contains no usable labeled rows")
    support = confusion.sum(axis=1)
    predicted_support = confusion.sum(axis=0)
    recall = np.divide(
        np.diag(confusion),
        support,
        out=np.zeros(3, dtype=np.float64),
        where=support > 0,
    )
    precision = np.divide(
        np.diag(confusion),
        predicted_support,
        out=np.zeros(3, dtype=np.float64),
        where=predicted_support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(3, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    return {
        "rows": rows,
        "cross_entropy": log_loss_sum / rows,
        "training_class_frequency_baseline_cross_entropy": baseline_log_loss_sum / rows,
        "accuracy": float(np.trace(confusion) / rows),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "class_support_stop_timeout_profit": support.tolist(),
        "confusion_matrix_actual_rows_predicted_columns": confusion.tolist(),
    }


def _evaluate_checkpoint(
    checkpoint_path: Path,
    test_data: Path,
    test_manifest: dict[str, Any],
    training_manifest: dict[str, Any],
    *,
    target: str,
    ticks_root: Path,
    batch_rows: int,
    batch_size: int,
) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from pytorch_forecasting import TimeSeriesDataSet

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get("target") != target:
        raise ValueError(f"{checkpoint_path.name} was trained for another target")
    features = training_manifest["feature_names"]
    model_config = checkpoint.get("model_config", {})
    if model_config.get("features") != features:
        raise ValueError(f"{checkpoint_path.name} feature metadata does not match")
    if not isinstance(checkpoint.get("dataset_parameters"), dict):
        raise ValueError(f"{checkpoint_path.name} is missing dataset parameters")

    baseline = np.asarray(
        training_manifest["class_frequency_baseline_probabilities"],
        dtype=np.float64,
    )
    if baseline.shape != (3,) or not np.isfinite(baseline).all() or (baseline <= 0).any():
        raise ValueError("Training manifest contains invalid class-frequency probabilities")
    baseline /= baseline.sum()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parquet = pq.ParquetFile(test_data)
    row_count = int(test_manifest.get("row_count", -1))
    available = set(parquet.schema_arrow.names)
    mask_name = target.replace("_target_label", "_label_mask")
    required = {
        *features,
        target,
        mask_name,
        "timestamp",
        "label_atr_14",
    }
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"Test Parquet is missing required columns: {missing[:20]}")

    columns = [
        *features,
        target,
        mask_name,
        "timestamp",
        "label_atr_14",
    ]
    confusion = np.zeros((3, 3), dtype=np.int64)
    log_loss_sum = 0.0
    baseline_log_loss_sum = 0.0
    profit_signal_indices = []
    profit_signal_atr = {}
    history = None
    model = None
    encoder_length = int(model_config["encoder_length"])
    if batch_rows < encoder_length + 1 or batch_size < 1:
        raise ValueError("Batch rows must exceed encoder length and batch size must be positive")

    offset = 0
    batch_number = 0
    for batch in parquet.iter_batches(batch_size=batch_rows, columns=columns):
        batch_number += 1
        stop = offset + batch.num_rows
        current = batch.to_pandas()
        current["timestamp"] = pd.to_datetime(current["timestamp"], utc=True, errors="raise")
        current_indices = np.arange(offset, stop, dtype=np.int64)
        mask_values = pd.to_numeric(current[mask_name], errors="coerce")
        if mask_values.isna().any() or not mask_values.isin([0, 1]).all():
            raise ValueError(f"{mask_name} must contain only 0/1 values")
        mask = mask_values.to_numpy(dtype=bool)
        labels = pd.to_numeric(current[target], errors="coerce").to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        if not np.isin(labels[mask], [-1.0, 0.0, 1.0]).all():
            raise ValueError(f"{target} contains invalid labels marked usable")
        raw_atr = pd.to_numeric(current["label_atr_14"], errors="coerce").to_numpy(
            dtype=np.float64,
        )
        if (
            not np.isfinite(raw_atr[mask]).all()
            or (raw_atr[mask] <= 0).any()
        ):
            raise ValueError("Test rows contain invalid raw signal-bar ATR")
        current["target_class"] = np.where(mask, labels + 1, 0).astype(np.int64)
        current["sample_weight"] = mask.astype(np.float32)
        current["global_time_idx"] = current_indices

        if history is not None:
            prefix = history.copy()
            prefix["sample_weight"] = 0.0
            frame = pd.concat([prefix, current], ignore_index=True)
        else:
            frame = current
        segment_id = f"test_batch_{batch_number}"
        frame["segment_id"] = segment_id
        frame["time_idx"] = np.arange(len(frame), dtype=np.int64)

        if mask.any():
            feature_values = frame[features].to_numpy(dtype=np.float32)
            if not np.isfinite(feature_values).all():
                raise ValueError(f"Test batch {batch_number} has non-finite features")
            dataset = TimeSeriesDataSet.from_parameters(
                checkpoint["dataset_parameters"],
                frame[
                    [
                        *features,
                        "target_class",
                        "sample_weight",
                        "segment_id",
                        "time_idx",
                    ]
                ],
                stop_randomization=True,
                predict=False,
            )
            if model is None:
                model = _make_tft(
                    dataset,
                    hidden_size=int(model_config["hidden_size"]),
                    learning_rate=float(model_config["learning_rate"]),
                ).to(device)
                model.load_state_dict(checkpoint["state_dict"])
            index_lookup = {
                (segment_id, int(time_idx)): int(global_idx)
                for time_idx, global_idx in zip(
                    frame["time_idx"],
                    frame["global_time_idx"],
                )
            }
            metrics, probabilities, scored_indices = _evaluate(
                model,
                dataset,
                batch_size,
                device,
                index_lookup,
                baseline,
            )
            labels_by_index = dict(zip(current_indices[mask], labels[mask].astype(np.int64) + 1))
            actual = np.asarray([labels_by_index[int(index)] for index in scored_indices])
            predicted = probabilities.argmax(axis=1)
            np.add.at(confusion, (actual, predicted), 1)
            true_prob = np.clip(
                probabilities[np.arange(len(actual)), actual],
                1e-12,
                1.0,
            )
            baseline_prob = np.clip(baseline[actual], 1e-12, 1.0)
            log_loss_sum += float(-np.log(true_prob).sum())
            baseline_log_loss_sum += float(-np.log(baseline_prob).sum())
            profit_mask = predicted == 2
            selected = scored_indices[profit_mask]
            profit_signal_indices.extend(selected.tolist())
            if len(selected):
                atr_by_index = dict(zip(current_indices[mask], raw_atr[mask]))
                profit_signal_atr.update({
                    int(index): float(atr_by_index[int(index)])
                    for index in selected
                })

        history = frame.tail(encoder_length).copy()
        offset = stop
        if batch_number % 20 == 0:
            print(
                f"{checkpoint_path.name}: read {stop:,}/{row_count:,} rows; "
                f"scored {int(confusion.sum()):,}",
                flush=True,
            )

    if offset != row_count:
        raise ValueError(f"Test Parquet has {offset} rows; manifest declares {row_count}")
    if model is None:
        raise ValueError("Test dataset contains no usable labels for this target")

    timestamps = pd.DatetimeIndex(pd.to_datetime(
        pq.read_table(test_data, columns=["timestamp"])["timestamp"].to_pandas(),
        utc=True,
    ))
    if (
        len(timestamps) != row_count
        or timestamps.isna().any()
        or not timestamps.is_monotonic_increasing
        or timestamps.has_duplicates
    ):
        raise ValueError("Test timestamps must be valid, increasing, and match the manifest")
    horizon_bars = int(test_manifest["label_contract"]["horizon_bars"])
    candidates = pd.DataFrame({
        "time_idx": encoder_length,
        "global_time_idx": profit_signal_indices,
        "sample_weight": 1.0,
        "raw_atr_price": [
            profit_signal_atr[index] for index in profit_signal_indices
        ],
    })
    outcomes = {}
    if not candidates.empty:
        candidate_months = timestamps.take(
            candidates["global_time_idx"].to_numpy(dtype=np.int64)
        ).to_period("M")
        for _, group in candidates.groupby(candidate_months, sort=True):
            quote_minutes = _load_validation_quotes(
                ticks_root,
                [group],
                timestamps,
                encoder_length=encoder_length,
                horizon_bars=horizon_bars,
            )
            outcomes.update(_build_validation_trade_outcomes(
                [group],
                timestamps,
                quote_minutes,
                target=target,
                encoder_length=encoder_length,
                horizon_bars=horizon_bars,
                profit_atr=float(test_manifest["label_contract"]["profit_atr"]),
                stop_atr=float(test_manifest["label_contract"]["stop_atr"]),
            ))
    pnl = _validation_pnl_metrics(
        np.asarray(profit_signal_indices, dtype=np.int64),
        np.tile(np.asarray([[0.0, 0.0, 1.0]]), (len(profit_signal_indices), 1)),
        outcomes,
    )
    return {
        "checkpoint": str(checkpoint_path),
        "initialization": checkpoint.get("initialization"),
        "sample_weighting": checkpoint.get("sample_weighting"),
        "seed": checkpoint.get("seed"),
        **_class_metrics(confusion, log_loss_sum, baseline_log_loss_sum),
        "trading_pnl": pnl,
    }


def run_evaluation(
    test_data: Path,
    training_data: Path,
    model_dir: Path,
    output_dir: Path,
    target: str,
    ticks_root: Path,
    *,
    batch_rows: int = DEFAULT_BATCH_ROWS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    for path, option in (
        (test_data, "--data"),
        (training_data, "--training-data"),
        (model_dir / "manifest.json", "--model-dir manifest"),
    ):
        if not path.is_file():
            raise ValueError(f"{option} does not exist: {path}")
    if not ticks_root.is_dir():
        raise ValueError(f"--ticks-root directory does not exist: {ticks_root}")
    test_manifest, training_manifest, run_manifest = _verify_test_inputs(
        test_data,
        training_data,
        model_dir,
        target,
    )
    checkpoints = sorted(model_dir.glob("tft_*.pt"))
    if not checkpoints:
        raise ValueError(f"No TFT checkpoints found in {model_dir}")
    results = [
        _evaluate_checkpoint(
            checkpoint,
            test_data,
            test_manifest,
            training_manifest,
            target=target,
            ticks_root=ticks_root,
            batch_rows=batch_rows,
            batch_size=batch_size,
        )
        for checkpoint in checkpoints
    ]
    output_run = output_dir / (
        f"{target}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    )
    output_run.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "PASS",
        "target": target,
        "test_period_utc": [
            test_manifest["requested_start"],
            test_manifest["requested_end_exclusive"],
        ],
        "test_dataset": str(test_data),
        "training_preprocessor_dataset": str(training_data),
        "model_run_manifest": str(model_dir / "manifest.json"),
        "rows_per_batch": batch_rows,
        "models": results,
        "cost_basis": (
            "P&L includes bid/ask spread; commission and slippage are excluded"
        ),
        "evaluation_note": (
            "The 2025-2026 test labels were not used for training or checkpoint "
            "selection. P&L uses argmax profit-class signals and at most one open "
            "position per directional model."
        ),
    }
    result_path = output_run / "test_results.json"
    result["results_path"] = str(result_path)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Prepared 2025-2026 test Parquet")
    parser.add_argument("--training-data", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path, help="One TFT training run directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--target",
        required=True,
        choices=["buy_target_label", "sell_target_label"],
    )
    parser.add_argument(
        "--ticks-root",
        type=Path,
        required=True,
        help="Converted test tick Parquet folder, normally dataset/test",
    )
    parser.add_argument("--batch-rows", type=int, default=DEFAULT_BATCH_ROWS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_rows < 1 or args.batch_size < 1:
        parser.error("--batch-rows and --batch-size must be positive")
    run_evaluation(
        args.data,
        args.training_data,
        args.model_dir,
        args.output_dir,
        args.target,
        args.ticks_root,
        batch_rows=args.batch_rows,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
