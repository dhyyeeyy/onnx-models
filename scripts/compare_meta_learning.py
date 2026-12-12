"""Compare DDG-DA and Reptile on the single-instrument M1 proxy tasks."""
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

from scripts.train_ddg_da import (
    META_TRAIN_FRACTION,
    META_TUNE_FRACTION,
    PROXY_FEATURE_COUNT,
    _evaluate_meta_model,
    _make_task_tensors,
    _train_meta_model,
    prepare_m1_arrays,
    select_proxy_features,
    validate_m1_tasks,
)

REPTILE_ITERATIONS = 200
REPTILE_INNER_STEPS = 5
REPTILE_INNER_LR = 0.01
REPTILE_META_STEP = 0.1
TUNE_STEPS = (1, 5, 10, 20)
TUNE_LRS = (0.001, 0.01)


def reptile_adapt(
    initialization: torch.Tensor,
    task: dict[str, Any],
    *,
    steps: int,
    learning_rate: float,
) -> torch.Tensor:
    """Adapt a linear proxy initialization using only a task's training rows."""
    weights = initialization.clone()
    x, y = task["train_x"], task["train_y"]
    for _ in range(steps):
        error = x @ weights - y
        gradient = 2.0 * (x.T @ error) / len(y)
        weights = weights - learning_rate * gradient
    return weights


def reptile_meta_train(
    tasks: list[dict[str, Any]],
    *,
    iterations: int = REPTILE_ITERATIONS,
    inner_steps: int = REPTILE_INNER_STEPS,
    learning_rate: float = REPTILE_INNER_LR,
    meta_step: float = REPTILE_META_STEP,
    seed: int = 43,
) -> torch.Tensor:
    """Learn a linear-proxy initialization with Reptile's first-order update."""
    if not tasks or iterations < 1 or inner_steps < 1:
        raise ValueError("Reptile needs tasks and positive iteration/inner-step counts")
    if learning_rate <= 0 or not 0 < meta_step <= 1:
        raise ValueError("Reptile learning_rate and meta_step must be positive")

    initialization = torch.zeros(tasks[0]["train_x"].shape[1], dtype=torch.float32)
    rng = np.random.default_rng(seed)
    for task_idx in rng.integers(0, len(tasks), size=iterations):
        adapted = reptile_adapt(
            initialization,
            tasks[int(task_idx)],
            steps=inner_steps,
            learning_rate=learning_rate,
        )
        initialization = initialization + meta_step * (adapted - initialization)
        if not torch.isfinite(initialization).all():
            raise ValueError("Reptile produced a non-finite proxy initialization")
    return initialization


def evaluate_reptile(
    initialization: torch.Tensor,
    tasks: list[dict[str, Any]],
    *,
    steps: int,
    learning_rate: float,
) -> dict[str, Any]:
    records = []
    for task in tasks:
        adapted = reptile_adapt(
            initialization,
            task,
            steps=steps,
            learning_rate=learning_rate,
        )
        loss = torch.mean((task["test_x"] @ adapted - task["test_y"]) ** 2)
        value = float(loss.item())
        if not np.isfinite(value):
            raise ValueError(f"Reptile has non-finite MSE on task {task['task_id']}")
        records.append({"task_id": task["task_id"], "mse": value})
    return {
        "mean_mse": float(np.mean([row["mse"] for row in records])),
        "tasks": records,
    }


def tune_reptile(
    initialization: torch.Tensor,
    tasks: list[dict[str, Any]],
) -> tuple[int, float, dict[str, Any]]:
    candidates = []
    for learning_rate in TUNE_LRS:
        for steps in TUNE_STEPS:
            metrics = evaluate_reptile(
                initialization,
                tasks,
                steps=steps,
                learning_rate=learning_rate,
            )
            candidates.append((metrics["mean_mse"], steps, learning_rate, metrics))
    _, steps, learning_rate, metrics = min(candidates, key=lambda row: row[0])
    return steps, learning_rate, metrics


def _constant_train_mean(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    per_task = []
    for task in tasks:
        prediction = task["train_y"].mean()
        mse = float(torch.mean((task["test_y"] - prediction) ** 2).item())
        per_task.append({"task_id": task["task_id"], "mse": mse})
    return {
        "mean_mse": float(np.mean([row["mse"] for row in per_task])),
        "tasks": per_task,
    }


def compare_target(
    data_path: Path,
    tasks_path: Path,
    target: str,
    *,
    epochs: int = 20,
) -> dict[str, Any]:
    manifest_path = data_path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task_frame = pd.read_parquet(tasks_path)
    row_count = int(manifest["row_count"])
    purge_bars = int(manifest.get("task_contract", {}).get("train_purge_bars", 0))
    windows = validate_m1_tasks(task_frame, row_count, purge_bars=purge_bars)
    train_count = max(2, min(len(windows) - 2, int(len(windows) * META_TRAIN_FRACTION)))
    tune_count = max(
        1,
        min(len(windows) - train_count - 1, int(len(windows) * META_TUNE_FRACTION)),
    )
    validation_start = train_count + tune_count

    feature_names = manifest["feature_names"]
    proxy_features = select_proxy_features(
        data_path,
        feature_names,
        target,
        windows[0]["train_start_idx"],
        windows[0]["train_stop_idx"],
        feature_count=PROXY_FEATURE_COUNT,
    )
    mask_name = target.replace("_target_label", "_label_mask")
    frame = pd.read_parquet(data_path, columns=[
        "timestamp", "time_idx", target, mask_name, *proxy_features,
    ])
    _, features, labels, valid, time_idx = prepare_m1_arrays(
        frame, target, proxy_features,
    )
    if len(frame) != row_count or not np.array_equal(time_idx, np.arange(row_count)):
        raise ValueError("Dataset rows do not match the manifest or builder row indices")
    del frame

    prepared = [
        _make_task_tensors(window, features, labels, valid, purge_bars=purge_bars)
        for window in windows
    ]
    train_tasks = prepared[:train_count]
    tune_tasks = prepared[train_count:validation_start]
    holdout_tasks = prepared[validation_start:]

    ddgda_model, ddgda_best_epoch = _train_meta_model(
        train_tasks,
        tune_tasks,
        len(proxy_features),
        epochs,
        seed=43,
    )
    ddgda = _evaluate_meta_model(ddgda_model, holdout_tasks)

    reptile_initialization = reptile_meta_train(train_tasks, seed=43)
    reptile_steps, reptile_lr, reptile_tuning = tune_reptile(
        reptile_initialization,
        tune_tasks,
    )
    reptile = evaluate_reptile(
        reptile_initialization,
        holdout_tasks,
        steps=reptile_steps,
        learning_rate=reptile_lr,
    )
    zero_init = evaluate_reptile(
        torch.zeros_like(reptile_initialization),
        holdout_tasks,
        steps=reptile_steps,
        learning_rate=reptile_lr,
    )
    uniform = {
        "mean_mse": ddgda["uniform_mean_mse"],
        "tasks": [
            {"task_id": row["task_id"], "mse": row["uniform_mse"]}
            for row in ddgda["tasks"]
        ],
    }
    return {
        "target": target,
        "proxy_features": proxy_features,
        "proxy_feature_count": len(proxy_features),
        "task_counts": {
            "meta_train": train_count,
            "tune": tune_count,
            "holdout": len(holdout_tasks),
        },
        "holdout_task_ids": [task["task_id"] for task in holdout_tasks],
        "methods": {
            "uniform_ridge": uniform,
            "ddgda_weighted_ridge": {
                "mean_mse": ddgda["ddgda_mean_mse"],
                "tasks": [
                    {"task_id": row["task_id"], "mse": row["ddgda_mse"]}
                    for row in ddgda["tasks"]
                ],
                "selected_epoch": ddgda_best_epoch,
            },
            "reptile_linear_proxy": {
                **reptile,
                "meta_iterations": REPTILE_ITERATIONS,
                "meta_inner_steps": REPTILE_INNER_STEPS,
                "meta_learning_rate": REPTILE_INNER_LR,
                "meta_step_size": REPTILE_META_STEP,
                "tuned_adaptation_steps": reptile_steps,
                "tuned_adaptation_learning_rate": reptile_lr,
                "tune_mean_mse": reptile_tuning["mean_mse"],
            },
            "zero_init_linear_adaptation": {
                **zero_init,
                "adaptation_steps": reptile_steps,
                "adaptation_learning_rate": reptile_lr,
                "control": "same linear model and adaptation settings as Reptile, but no meta-trained initialization",
            },
            "constant_train_mean": _constant_train_mean(holdout_tasks),
        },
        "warning": (
            "Holdout tasks 24-30 were used in earlier reported evaluations. This is a "
            "side-by-side exploratory comparison, not a fresh untouched test."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    tasks_path = args.tasks or args.data.with_name("tasks.parquet")
    if not args.data.is_file() or not tasks_path.is_file():
        parser.error("--data and --tasks must point to existing Parquet files")
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    output = {
        "method": "side-by-side proxy comparison: uniform ridge, causal DDG-DA weighted ridge, Reptile linear proxy",
        "dataset": str(args.data),
        "epochs": args.epochs,
        "targets": {
            target: compare_target(args.data, tasks_path, target, epochs=args.epochs)
            for target in ("buy_target_label", "sell_target_label")
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / f"meta_methods_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir.mkdir(exist_ok=False)
    result_path = run_dir / "results.json"
    result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"RESULTS_PATH {result_path}")


if __name__ == "__main__":
    main()
