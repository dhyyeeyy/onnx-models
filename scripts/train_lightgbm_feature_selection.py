"""Write a report of model-safe pipeline features, constants, and correlations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _path in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.dataset_builder import load_tick_bars, resample_bars
from scripts.feature_pipeline import FeaturePipeline, build_feature_frame


DEFAULT_TICKS_ROOT = Path(__file__).resolve().parents[2] / "FINRL" / "dataset"
DEFAULT_REPORT = Path(__file__).resolve().parents[1] / "feature_selection_report.csv"
CONTEXT_TIMEFRAMES = ["M5", "M15", "H1"]
CORRELATION_ROWS = 10_000


def _latest_month(root: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    months = []
    for path in root.glob("year=*/month=*"):
        if not path.is_dir():
            continue
        try:
            year = int(path.parent.name.split("=")[1])
            month = int(path.name.split("=")[1])
            months.append(pd.Timestamp(year=year, month=month, day=1, tz="UTC"))
        except (IndexError, ValueError):
            continue
    if not months:
        raise FileNotFoundError(f"No year/month dataset partitions found in {root}")
    start = max(months)
    return start, start + pd.offsets.MonthBegin(1)


def summarize_features(
    values: np.ndarray,
    feature_names: list[str],
    correlation_threshold: float = 0.999,
) -> pd.DataFrame:
    """Mark constant and highly correlated features, preserving every input row."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError("Feature matrix width must match feature_names")
    if values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two rows of finite feature values")
    if not 0 < correlation_threshold <= 1:
        raise ValueError("correlation_threshold must be in (0, 1]")

    variance = values.var(axis=0)
    constant = np.ptp(values, axis=0) == 0
    sample_idx = np.linspace(
        0, len(values) - 1, num=min(len(values), CORRELATION_ROWS), dtype=np.int64
    )
    active = np.flatnonzero(~constant)
    correlation = np.zeros((len(feature_names), len(feature_names)), dtype=np.float32)
    if len(active) > 1:
        active_corr = pd.DataFrame(values[sample_idx][:, active]).corr().abs().fillna(0)
        correlation[np.ix_(active, active)] = active_corr.to_numpy(dtype=np.float32)

    rows = []
    kept: list[int] = []
    for index, name in enumerate(feature_names):
        partner = ""
        maximum = 0.0
        if not constant[index] and len(active) > 1:
            other = correlation[index].copy()
            other[constant] = 0.0
            other[index] = 0.0
            best = int(np.argmax(other))
            maximum = float(other[best])
            if maximum > 0:
                partner = feature_names[best]

        duplicate = None
        if not constant[index]:
            duplicate = next(
                (
                    previous for previous in kept
                    if correlation[index, previous] >= correlation_threshold
                ),
                None,
            )
        if constant[index]:
            status = "constant"
        elif duplicate is not None:
            status = "correlated_duplicate"
            partner = feature_names[duplicate]
        else:
            status = "kept"
            kept.append(index)

        rows.append({
            "feature": name,
            "variance": float(variance[index]),
            "max_abs_correlation": maximum,
            "most_correlated_feature": partner,
            "status": status,
        })
    return pd.DataFrame(rows)


def generate_feature_report(
    ticks_root: str | Path,
    output_path: str | Path,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    correlation_threshold: float = 0.999,
) -> pd.DataFrame:
    """Run the feature pipeline for a date range and save its filter report."""
    start_ts, end_ts = pd.to_datetime(start, utc=True), pd.to_datetime(end, utc=True)
    if end_ts <= start_ts:
        raise ValueError("end must be later than start")

    m1 = load_tick_bars(
        ticks_root, start_ts, end_ts, horizon_bars=32, warmup_days=20
    )
    bars = {"M1": m1}
    bars.update({tf: resample_bars(m1, tf) for tf in CONTEXT_TIMEFRAMES})
    frame = build_feature_frame(bars, "M1", CONTEXT_TIMEFRAMES)
    lo = int(frame["timestamp"].searchsorted(start_ts))
    hi = int(frame["timestamp"].searchsorted(end_ts))
    if hi - lo < 2:
        raise ValueError("Date range contains fewer than two feature rows")

    pipeline = FeaturePipeline(warmup=0)
    pipeline.fit_for_feature_selection(frame, lo, hi)
    values = pipeline.transform(frame.iloc[lo:hi])
    report = summarize_features(values, pipeline.feature_names, correlation_threshold)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks-root", type=Path, default=DEFAULT_TICKS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--start", help="UTC start date; defaults to latest dataset month")
    parser.add_argument("--end", help="Exclusive UTC end date; defaults to latest dataset month")
    parser.add_argument("--correlation-threshold", type=float, default=0.999)
    args = parser.parse_args()

    if bool(args.start) != bool(args.end):
        parser.error("--start and --end must be provided together")
    if args.start:
        start, end = args.start, args.end
    else:
        start, end = _latest_month(args.ticks_root)
    report = generate_feature_report(
        args.ticks_root, args.output, start, end, args.correlation_threshold
    )
    print(
        f"Feature report saved to {args.output} "
        f"({len(report)} features; "
        f"{int(report['status'].eq('constant').sum())} constant; "
        f"{int(report['status'].eq('correlated_duplicate').sum())} correlated duplicates)"
    )


if __name__ == "__main__":
    main()
