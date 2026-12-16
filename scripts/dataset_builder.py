"""Build a labeled, chronological dataset for TFT and DDG-DA experiments."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.feature_pipeline import (
    FeaturePipeline,
    build_feature_frame,
    load_selected_features,
    validate_selected_feature_columns,
)

TIMEFRAME_RULES = {"M1": "1min", "M5": "5min", "M15": "15min", "H1": "1h"}
TICK_COLUMNS = ["timestamp", "bid_price", "ask_price"]
EXNESS_TICK_COLUMNS = ["Symbol", "Timestamp", "Bid", "Ask"]


def _utc(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _normalise_bars(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in bars.columns]
    if missing:
        raise ValueError(f"{timeframe}: missing bar columns: {missing}")
    out = bars.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    if out["timestamp"].isna().any():
        raise ValueError(f"{timeframe}: invalid timestamps")
    for col in required[1:]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    return out.reset_index(drop=True)


def ticks_to_m1_fragments(ticks: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one tick-file fragment into UTC M1 midpoint candles."""
    missing = [col for col in TICK_COLUMNS if col not in ticks.columns]
    if missing:
        raise ValueError(f"Tick data missing columns: {missing}")
    frame = ticks[TICK_COLUMNS].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["bid_price"] = pd.to_numeric(frame["bid_price"], errors="coerce")
    frame["ask_price"] = pd.to_numeric(frame["ask_price"], errors="coerce")
    valid = (
        frame["timestamp"].notna()
        & np.isfinite(frame["bid_price"])
        & np.isfinite(frame["ask_price"])
        & (frame["bid_price"] > 0)
        & (frame["ask_price"] >= frame["bid_price"])
    )
    frame = frame.loc[valid].sort_values("timestamp", kind="stable")
    if frame.empty:
        return pd.DataFrame(columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "first_tick_timestamp", "last_tick_timestamp",
        ])

    frame["mid"] = (frame["bid_price"] + frame["ask_price"]) / 2.0
    frame["timestamp_m1"] = frame["timestamp"].dt.floor("min")
    bars = frame.groupby("timestamp_m1", sort=True).agg(
        open=("mid", "first"),
        high=("mid", "max"),
        low=("mid", "min"),
        close=("mid", "last"),
        volume=("mid", "size"),
        first_tick_timestamp=("timestamp", "first"),
        last_tick_timestamp=("timestamp", "last"),
    )
    return bars.rename_axis("timestamp").reset_index()


def combine_m1_fragments(fragments: list[pd.DataFrame]) -> pd.DataFrame:
    fragments = [frame for frame in fragments if not frame.empty]
    if not fragments:
        raise ValueError("No valid tick data found in the selected period")
    combined = pd.concat(fragments, ignore_index=True)
    combined = combined.sort_values(
        ["timestamp", "first_tick_timestamp", "last_tick_timestamp"], kind="stable"
    )
    bars = combined.groupby("timestamp", as_index=False, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    bars["volume"] = bars["volume"].astype("float32")
    return bars


def _read_exness_zip_fragments(
    path: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    chunk_rows: int = 500_000,
) -> list[pd.DataFrame]:
    fragments = []
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path} must contain exactly one CSV file")
        with archive.open(members[0]) as stream:
            chunks = pd.read_csv(
                stream,
                usecols=EXNESS_TICK_COLUMNS,
                chunksize=chunk_rows,
                quoting=csv.QUOTE_MINIMAL,
            )
            for chunk in chunks:
                symbols = chunk["Symbol"].dropna().astype(str).str.strip().str.upper().unique()
                if len(symbols) and set(symbols) != {"XAUUSD"}:
                    raise ValueError(
                        f"{path} contains symbols other than XAUUSD: {symbols.tolist()}"
                    )
                ticks = chunk.rename(columns={
                    "Timestamp": "timestamp",
                    "Bid": "bid_price",
                    "Ask": "ask_price",
                })[TICK_COLUMNS]
                ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True, errors="coerce")
                ticks = ticks.loc[
                    ticks["timestamp"].ge(start) & ticks["timestamp"].lt(end)
                ]
                if not ticks.empty:
                    fragments.append(ticks_to_m1_fragments(ticks))
    return fragments


def resample_bars(m1_bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if timeframe not in TIMEFRAME_RULES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    bars = _normalise_bars(m1_bars, "M1").set_index("timestamp")
    grouped = bars.resample(TIMEFRAME_RULES[timeframe], label="left", closed="left")
    out = grouped.agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])
    out.index.name = "timestamp"
    return out.reset_index()


def load_tick_bars(
    tick_root: str | Path,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    horizon_bars: int = 32,
    warmup_days: int = 20,
) -> pd.DataFrame:
    """Read only intersecting year/month partitions and aggregate their ticks."""
    root = Path(tick_root)
    if not root.exists():
        raise FileNotFoundError(f"Tick dataset directory not found: {root}")
    start_ts, end_ts = _utc(start), _utc(end)
    if end_ts <= start_ts:
        raise ValueError("end must be later than start")
    if horizon_bars < 1 or warmup_days < 0:
        raise ValueError("horizon_bars must be positive and warmup_days non-negative")
    read_start = start_ts - pd.Timedelta(days=warmup_days)
    read_end = end_ts + pd.Timedelta(minutes=horizon_bars + 1)

    parquet_files = sorted(root.rglob("*.parquet"))
    parquet_paths = {path.resolve() for path in parquet_files}
    zip_files = [
        path for path in root.rglob("*.zip")
        if path.with_suffix(".parquet").resolve() not in parquet_paths
    ]
    files = [*parquet_files, *sorted(zip_files)]
    fragments = []
    for path in files:
        year_match = re.search(r"(?:year=|_)(\d{4})(?:\D|$)", str(path))
        month_match = re.search(r"month=(\d{1,2})", str(path))
        if year_match and month_match:
            month_start = pd.Timestamp(
                int(year_match.group(1)), int(month_match.group(1)), 1, tz="UTC"
            )
            month_end = month_start + pd.offsets.MonthBegin(1)
            if month_end <= read_start or month_start >= read_end:
                continue
        elif year_match:
            year_start = pd.Timestamp(int(year_match.group(1)), 1, 1, tz="UTC")
            year_end = year_start + pd.DateOffset(years=1)
            if year_end <= read_start or year_start >= read_end:
                continue
        if path.suffix.lower() == ".zip":
            fragments.extend(_read_exness_zip_fragments(path, read_start, read_end))
        else:
            ticks = pd.read_parquet(path, columns=TICK_COLUMNS)
            ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True, errors="coerce")
            ticks = ticks.loc[
                ticks["timestamp"].ge(read_start) & ticks["timestamp"].lt(read_end)
            ]
            if not ticks.empty:
                fragments.append(ticks_to_m1_fragments(ticks))
    bars = combine_m1_fragments(fragments)
    return bars.loc[
        bars["timestamp"].ge(read_start) & bars["timestamp"].lt(read_end)
    ].reset_index(drop=True)


def triple_barrier_targets(
    bars: pd.DataFrame,
    horizon_bars: int = 32,
    profit_atr: float = 2.0,
    stop_atr: float = 1.0,
) -> pd.DataFrame:
    """Create separate ternary buy/sell outcomes from the next bar's open."""
    if horizon_bars < 1 or profit_atr <= 0 or stop_atr <= 0:
        raise ValueError("horizon_bars, profit_atr, and stop_atr must be positive")
    required = ["timestamp", "open", "high", "low", "atr_14"]
    missing = [col for col in required if col not in bars.columns]
    if missing:
        raise ValueError(f"Triple-barrier input missing columns: {missing}")

    frame = bars[required].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if frame["timestamp"].isna().any():
        raise ValueError("Triple-barrier input contains invalid timestamps")
    for col in required[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

    n = len(frame)
    labels = {
        "buy_target_label": np.full(n, np.nan),
        "sell_target_label": np.full(n, np.nan),
    }
    end_times = {
        "buy_label_end_timestamp": np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]"),
        "sell_label_end_timestamp": np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]"),
    }
    if n > horizon_bars:
        signal = np.arange(n - horizon_bars)
        entry_idx = signal + 1
        entry = frame["open"].to_numpy(float)[entry_idx]
        atr = frame["atr_14"].to_numpy(float)[signal]
        valid = np.isfinite(entry) & np.isfinite(atr) & (atr > 0)
        times = frame["timestamp"].to_numpy(dtype="datetime64[ns]")
        highs, lows = frame["high"].to_numpy(float), frame["low"].to_numpy(float)

        for side in ("buy", "sell"):
            pending = valid.copy()
            outcome = labels[f"{side}_target_label"]
            ends = end_times[f"{side}_label_end_timestamp"]
            if side == "buy":
                target = entry + profit_atr * atr
                stop = entry - stop_atr * atr
            else:
                target = entry - profit_atr * atr
                stop = entry + stop_atr * atr

            for offset in range(horizon_bars):
                future_idx = signal + 1 + offset
                if side == "buy":
                    target_hit = highs[future_idx] >= target
                    stop_hit = lows[future_idx] <= stop
                else:
                    target_hit = lows[future_idx] <= target
                    stop_hit = highs[future_idx] >= stop
                both = pending & target_hit & stop_hit
                target_first = pending & target_hit & ~stop_hit
                stop_first = pending & stop_hit & ~target_hit
                resolved = both | target_first | stop_first
                outcome[signal[target_first]] = 1.0
                outcome[signal[stop_first]] = -1.0
                ends[signal[resolved]] = times[future_idx[resolved]]
                pending &= ~resolved

            timeout = pending
            outcome[signal[timeout]] = 0.0
            final_idx = signal + horizon_bars
            ends[signal[timeout]] = times[final_idx[timeout]]

    result = pd.DataFrame({
        "timestamp": frame["timestamp"].to_numpy(),
        **{
            name: pd.array(values, dtype="Int8")
            for name, values in labels.items()
        },
        **end_times,
    })
    return result


def build_task_index(
    row_count: int,
    initial_train_bars: int,
    test_bars: int,
    horizon_bars: int,
    step_bars: int | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> pd.DataFrame:
    """Create expanding chronological train/test tasks with label-horizon purging."""
    step = test_bars if step_bars is None else step_bars
    end = row_count if end_idx is None else end_idx
    if min(initial_train_bars, test_bars, horizon_bars, step) < 1:
        raise ValueError("Task sizes and horizon must be positive")
    if initial_train_bars <= horizon_bars:
        raise ValueError("initial_train_bars must exceed the label horizon")
    if not 0 <= start_idx < end <= row_count:
        raise ValueError(f"Invalid task range [{start_idx}, {end}) for {row_count} rows")

    tasks = []
    test_start = start_idx + initial_train_bars
    task_id = 0
    while test_start + test_bars <= end:
        train_stop = test_start - horizon_bars
        if train_stop <= start_idx:
            break
        tasks.append({
            "task_id": task_id,
            "train_start_idx": start_idx,
            "train_stop_idx": train_stop,
            "test_start_idx": test_start,
            "test_stop_idx": test_start + test_bars,
        })
        task_id += 1
        test_start += step
    if not tasks:
        raise ValueError(
            f"No complete tasks fit [{start_idx}, {end}) with initial train={initial_train_bars}, "
            f"test={test_bars}, step={step}"
        )
    return pd.DataFrame(tasks)


def build_supervised_dataset(
    bars_by_timeframe: dict[str, pd.DataFrame],
    base_timeframe: str,
    context_timeframes: list[str],
    initial_train_bars: int,
    test_bars: int,
    step_bars: int | None = None,
    horizon_bars: int = 32,
    profit_atr: float = 2.0,
    stop_atr: float = 1.0,
    warmup: int = 300,
    task_start: str | pd.Timestamp | None = None,
    task_end: str | pd.Timestamp | None = None,
    feature_allowlist: list[str] | None = None,
    preprocessor_state: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Build model features, triple-barrier targets, and purged DDG-DA tasks."""
    if base_timeframe != "M1":
        raise ValueError("Tick-based dataset builder currently requires M1 as its base timeframe")
    if not {"M5", "M15", "H1"}.issubset(context_timeframes):
        raise ValueError("M1 datasets require M5, M15, and H1 context timeframes")

    feature_frame = build_feature_frame(bars_by_timeframe, base_timeframe, context_timeframes)
    selected_features = (
        load_selected_features() if feature_allowlist is None else feature_allowlist
    )
    validate_selected_feature_columns(feature_frame, selected_features)
    labels = triple_barrier_targets(
        feature_frame,
        horizon_bars=horizon_bars,
        profit_atr=profit_atr,
        stop_atr=stop_atr,
    )
    frame = feature_frame.merge(labels, on="timestamp", how="left", validate="one_to_one")
    task_start_idx = (
        0 if task_start is None
        else int(frame["timestamp"].searchsorted(_utc(task_start), side="left"))
    )
    task_end_idx = (
        len(frame) if task_end is None
        else int(frame["timestamp"].searchsorted(_utc(task_end), side="left"))
    )
    tasks = build_task_index(
        len(frame),
        initial_train_bars,
        test_bars,
        horizon_bars,
        step_bars,
        start_idx=task_start_idx,
        end_idx=task_end_idx,
    )

    first_train_stop = int(tasks.iloc[0]["train_stop_idx"])
    if preprocessor_state is None:
        pipeline = FeaturePipeline(warmup=warmup, allowlist=selected_features)
        pipeline.fit_structure(frame, task_start_idx, first_train_stop)
        if not pipeline.columns:
            raise ValueError("No eligible feature columns survived training-only selection")
        pipeline.fit_scaler(frame, task_start_idx, first_train_stop)
    else:
        pipeline = FeaturePipeline.from_state(preprocessor_state)
        unavailable = [
            name for name in pipeline.columns
            if name not in frame.columns and name not in {"hour_sin", "hour_cos", "dow_sin", "dow_cos"}
        ]
        if unavailable:
            raise ValueError(
                f"Saved preprocessing state requires missing feature columns: {unavailable[:20]}"
            )
    x = pipeline.transform(frame)

    row_safe = pd.Series(False, index=frame.index)
    if "pattern_row_safe" in frame.columns:
        row_safe = pd.to_numeric(frame["pattern_row_safe"], errors="coerce").eq(1)
    in_requested_period = pd.Series(
        (np.arange(len(frame)) >= task_start_idx) & (np.arange(len(frame)) < task_end_idx),
        index=frame.index,
    )
    buy_labels = frame["buy_target_label"]
    sell_labels = frame["sell_target_label"]
    dataset = pd.DataFrame({
        "timestamp": frame["timestamp"],
        "time_idx": np.arange(len(frame), dtype=np.int64),
        **{name: x[:, i] for i, name in enumerate(pipeline.feature_names)},
        "label_atr_14": frame["atr_14"].to_numpy(copy=True),
        "buy_target_label": buy_labels,
        "sell_target_label": sell_labels,
        "buy_label_mask": (buy_labels.notna() & row_safe & in_requested_period).astype("int8"),
        "sell_label_mask": (sell_labels.notna() & row_safe & in_requested_period).astype("int8"),
        "row_safe": row_safe.astype("int8"),
        "in_requested_period": in_requested_period.astype("int8"),
        "buy_label_end_timestamp": frame["buy_label_end_timestamp"],
        "sell_label_end_timestamp": frame["sell_label_end_timestamp"],
    })

    for col in ["train_start_idx", "train_stop_idx", "test_start_idx", "test_stop_idx"]:
        tasks[col.replace("_idx", "_timestamp")] = tasks[col].map(
            lambda idx: frame["timestamp"].iloc[int(idx)]
            if int(idx) < len(frame) else pd.NaT
        )

    manifest = {
        "format_version": 1,
        "base_timeframe": base_timeframe,
        "context_timeframes": context_timeframes,
        "row_count": int(len(dataset)),
        "requested_period_row_count": int(in_requested_period.sum()),
        "feature_count": len(pipeline.feature_names),
        "feature_names": pipeline.feature_names,
        "feature_selection_audit": {
            "selected_candidates": len(selected_features),
            "emitted_model_features": len(pipeline.feature_names),
            "selected_but_not_emitted": {
                name: pipeline.report.get(name, "not_emitted")
                for name in selected_features
                if name not in pipeline.feature_names
            },
        },
        "selected_feature_source": "selected_features.csv minus correlated_duplicate/constant",
        "input_contract": {
            "source": "single-symbol XAUUSD tick CSV archives (or normalized tick Parquet)",
            "tick_columns": ["timestamp", "bid_price", "ask_price"],
            "base_timeframe": base_timeframe,
            "context_timeframes": context_timeframes,
        },
        "output_contract": {
            "row_granularity": "one row per M1 timestamp",
            "instrument_column": False,
            "model_inputs": "exactly feature_names",
            "other_columns": [
                "timestamp", "time_idx", "label_atr_14",
                "buy_target_label", "sell_target_label",
                "buy_label_mask", "sell_label_mask", "row_safe", "in_requested_period",
                "buy_label_end_timestamp", "sell_label_end_timestamp",
            ],
        },
        "targets": ["buy_target_label", "sell_target_label"],
        "target_encoding": {
            "1": "that direction's profit barrier hit first",
            "-1": "that direction's stop barrier hit first",
            "0": "neither barrier hit within the horizon",
            "null": "unresolved, ambiguous, or insufficient future bars",
        },
        "label_contract": {
            "entry": "next M1 bar open after signal bar close",
            "atr": "raw signal-bar ATR in XAUUSD quote-price units, stored as label_atr_14",
            "profit_atr": profit_atr,
            "stop_atr": stop_atr,
            "horizon_bars": horizon_bars,
            "same_bar_double_touch": "unresolved and masked",
            "timeout": "neutral (0)",
        },
        "task_contract": {
            "scheme": "expanding chronological train, then future test",
            "initial_train_bars": initial_train_bars,
            "test_bars": test_bars,
            "step_bars": test_bars if step_bars is None else step_bars,
            "train_purge_bars": horizon_bars,
            "task_period_start_idx": task_start_idx,
            "task_period_end_idx": task_end_idx,
        },
        "preprocessing_fit": (
            "loaded saved training preprocessor state"
            if preprocessor_state is not None
            else "first task's purged training rows only"
        ),
        "usable_buy_labels": int(dataset["buy_label_mask"].sum()),
        "usable_sell_labels": int(dataset["sell_label_mask"].sum()),
    }
    return dataset, tasks, pipeline.to_state(), manifest


def write_dataset(
    output_dir: str | Path,
    dataset: pd.DataFrame,
    tasks: pd.DataFrame,
    pipeline_state: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output / "dataset.parquet", index=False)
    tasks.to_parquet(output / "tasks.parquet", index=False)
    state = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in pipeline_state.items()
    }
    (output / "preprocessor_state.json").write_text(
        json.dumps(state, indent=2, default=str), encoding="utf-8"
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ticks-root", type=Path, default=PROJECT_ROOT / "dataset",
        help="Raw tick root (defaults to onnx-models/dataset)",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start", required=True, help="First output timestamp, UTC")
    parser.add_argument("--end", required=True, help="Exclusive output end timestamp, UTC")
    parser.add_argument("--initial-train-bars", required=True, type=int)
    parser.add_argument("--test-bars", required=True, type=int)
    parser.add_argument("--step-bars", type=int)
    parser.add_argument("--warmup-days", type=int, default=20)
    parser.add_argument(
        "--preprocessor-state",
        type=Path,
        help="Load a saved training preprocessor state instead of fitting a new one",
    )
    args = parser.parse_args()

    horizon = 32
    preprocessor_state = None
    if args.preprocessor_state is not None:
        if not args.preprocessor_state.is_file():
            parser.error(f"--preprocessor-state file does not exist: {args.preprocessor_state}")
        preprocessor_state = json.loads(
            args.preprocessor_state.read_text(encoding="utf-8")
        )
    start, end = _utc(args.start), _utc(args.end)
    m1 = load_tick_bars(
        args.ticks_root, start, end, horizon_bars=horizon, warmup_days=args.warmup_days
    )
    bars = {"M1": m1}
    for timeframe in ["M5", "M15", "H1"]:
        bars[timeframe] = resample_bars(m1, timeframe)
    dataset, tasks, state, manifest = build_supervised_dataset(
        bars,
        "M1",
        ["M5", "M15", "H1"],
        initial_train_bars=args.initial_train_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
        horizon_bars=horizon,
        task_start=start,
        task_end=end,
        preprocessor_state=preprocessor_state,
    )
    start_ts, end_ts = _utc(args.start), _utc(args.end)
    manifest["requested_start"] = start_ts.isoformat()
    manifest["requested_end_exclusive"] = end_ts.isoformat()
    manifest["source_tick_root"] = str(args.ticks_root)
    write_dataset(args.output_dir, dataset, tasks, state, manifest)
    print(json.dumps({
        "status": "PASS",
        "rows": len(dataset),
        "selected_candidates": manifest["feature_selection_audit"]["selected_candidates"],
        "features": manifest["feature_count"],
        "tasks": len(tasks),
        "output_dir": str(args.output_dir),
    }))


if __name__ == "__main__":
    main()
