"""
Feature pipeline: builds P3 features from bars and prepares PPO MarketData.

Design rules (each one fixes a bug found in the review):
  * EVERY P3 feature column that is model-safe reaches the policy (allowlist ∩ columns,
    or all numeric columns if no allowlist), EXCEPT columns blocked below.
  * Blocked: centred (look-ahead) P3H swing columns, gap look-ahead columns, raw price
    levels (non-stationary), raw calendar columns, metadata/flags/strings/timestamps.
  * Price-unit indicators are divided by ATR (or ATR by close) -> stationary.
  * Heavy-tailed "bars since" counters are log-compressed.
  * NaNs are explicit: median fill + `__isna` indicator (never silently 0 = "real value").
  * Structure decisions (columns kept, dedup) and scaler statistics use TRAIN rows only.
  * Time is encoded cyclically (sin/cos) instead of raw hour/day.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from trading_env import MarketData
import p3ab_build_core_features as p3ab
import p3f_advanced_indicator_pack as p3f
import p3h2_live_safe_confirmed_structure as p3h2
import p3h_market_structure_features as p3h
import p3j_mtf_asof_alignment as p3j
import p3k_mtf_swing_confluence_zones as p3k
import p3l_candlestick_pattern_scores as p3l


TF_PREFIX = re.compile(r"^(M1|M5|M15|M30|H1|H4|D1)_")

# ---- columns that must never reach the model -------------------------------------
RAW_PRICE_BASE = {
    "open", "high", "low", "close", "volume", "prev_close",
    "sma_20", "sma_50", "ema_20", "ema_50", "ema_200", "volume_sma_20",
    "bb_mid_20", "bb_upper_20", "bb_lower_20",
    "donchian_high_20", "donchian_low_20", "donchian_mid_20",
    "keltner_mid_20", "keltner_upper_20", "keltner_lower_20",
    "rolling_vwap_20", "rolling_vwap_50",
    "swing_high_price", "swing_low_price",
    "confirmed_swing_high_price", "confirmed_swing_low_price",
    "confirmed_last_swing_high", "confirmed_last_swing_low",
    "confirmed_prev_swing_high", "confirmed_prev_swing_low",
}
# Original P3H columns use centred windows (need FUTURE bars) -> look-ahead.
LEAKY_P3H_BASE = {
    "swing_high", "swing_low", "last_swing_high", "last_swing_low",
    "prev_swing_high", "prev_swing_low", "bars_since_swing_high", "bars_since_swing_low",
    "higher_high", "lower_high", "higher_low", "lower_low",
    "break_of_structure_bull", "break_of_structure_bear", "choch_bull", "choch_bear",
    "liquidity_sweep_high", "liquidity_sweep_low",
    "structure_bull_score", "structure_bear_score", "structure_score_net",
    "structure_trend", "structure_trend_bull", "structure_trend_bear", "structure_trend_range",
    "distance_to_last_swing_high", "distance_to_last_swing_low",
    "distance_to_last_swing_high_pct", "distance_to_last_swing_low_pct",
    "distance_to_last_swing_high_atr", "distance_to_last_swing_low_atr",
    "near_last_swing_high", "near_last_swing_low",
    "structure_swing_window", "structure_lookback_bars",
}
FORBIDDEN_BASE = {
    "bars_to_next_large_gap", "pre_gap_risk_bars_remaining", "pre_gap_risk_score_linear",
    "pre_gap_risk_score_exp", "pre_gap_risk_score", "is_pre_large_gap_risk",
}
FORBIDDEN_RE = re.compile(r"(^pre_gap_|next_large_gap|^future_|^fwd_|_fwd_|target|label)")
TIME_RAW = {"hour", "day_of_week", "month", "year"}
EXACT_DUPLICATES = {"roc_5", "roc_10"}  # identical to ret_5 / ret_10
META_BASE = {"timestamp", "symbol", "timeframe", "time_idx", "ddg_da_sample_weight"}
META_SUFFIX = (
    "_row_safe", "_safety_reason", "_available_at_timestamp", "_source_timestamp",
    "_context_fresh", "_context_feature_safe", "_context_confirmed_structure_safe",
)

# ---- stationarity transforms --------------------------------------------------------
ATR_SCALED = {
    "macd_line", "macd_signal", "macd_hist", "macd_hist_slope",
    "ema_20_slope", "ema_50_slope", "candle_range", "candle_body",
    "upper_wick", "lower_wick", "momentum_10", "tr",
    "confirmed_distance_to_last_swing_high", "confirmed_distance_to_last_swing_low",
    "mtf_nearest_resistance_distance", "mtf_nearest_support_distance",
}
LOG_COUNT_PATTERNS = ("bars_since", "age_bars")
COUNT_SENTINEL = 500.0

SAFE_FLAG_COLS = [
    "is_feature_row_safe", "confirmed_structure_row_safe", "mtf_context_row_safe",
    "mtf_confluence_row_safe", "pattern_row_safe",
]
SAFE_FLAG_BASES = set(SAFE_FLAG_COLS)
CYC_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_selected_features(
    selected_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> list[str]:
    """Load selected features in file order, excluding reported duplicates/constants."""
    selected_path = Path(selected_path) if selected_path else PROJECT_ROOT / "selected_features.csv"
    report_path = Path(report_path) if report_path else PROJECT_ROOT / "feature_selection_report.csv"
    selected = pd.read_csv(selected_path)
    report = pd.read_csv(report_path)
    for frame, path in ((selected, selected_path), (report, report_path)):
        if not {"feature", "status"}.issubset(frame.columns):
            raise ValueError(f"{path} must contain 'feature' and 'status' columns")
        if frame["feature"].isna().any() or frame["feature"].duplicated().any():
            raise ValueError(f"{path} contains empty or duplicate feature names")

    blacklist = set(
        report.loc[
            report["status"].astype(str).str.strip().str.lower().isin(
                {"correlated_duplicate", "constant"}
            ),
            "feature",
        ].astype(str)
    )
    names = selected.loc[
        selected["status"].astype(str).str.strip().str.lower().eq("kept"),
        "feature",
    ].astype(str).tolist()
    names = [name for name in names if name not in blacklist]
    if not names:
        raise ValueError("No selected features remain after applying the feature blacklist")
    return names


def validate_selected_feature_columns(df: pd.DataFrame, names: list[str]) -> None:
    missing = [
        name for name in names
        if name not in df.columns and name not in CYC_COLS and not name.endswith("__isna")
    ]
    if missing:
        raise ValueError(
            f"Selected features are missing from the engineered frame ({len(missing)}): "
            f"{missing[:20]}"
        )


def split_prefix(name: str) -> tuple[str, str]:
    m = TF_PREFIX.match(name)
    return (m.group(0), name[m.end():]) if m else ("", name)


def exclusion_reason(name: str, dtype) -> str | None:
    _, base = split_prefix(name)
    if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return "non_numeric"
    if base in META_BASE or base in SAFE_FLAG_BASES or name.endswith(META_SUFFIX):
        return "metadata"
    if base in FORBIDDEN_BASE or FORBIDDEN_RE.search(base):
        return "forbidden_lookahead"
    if base in LEAKY_P3H_BASE:
        return "centered_swing_lookahead"
    if base in RAW_PRICE_BASE:
        return "raw_price_level"
    if base in TIME_RAW:
        return "raw_calendar"
    if base in EXACT_DUPLICATES:
        return "exact_duplicate"
    return None


def extract_market(df: pd.DataFrame, warmup: int):
    """Raw arrays the environment needs (never fed to the model as features)."""
    open_ = df["open"].to_numpy(float)
    close = df["close"].to_numpy(float)
    atr = df["atr_14"].to_numpy(float)
    safe = np.ones(len(df), bool)
    for c in SAFE_FLAG_COLS:
        if c in df.columns:
            safe &= (pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy() == 1)
    safe &= np.isfinite(open_) & np.isfinite(close) & np.isfinite(atr) & (atr > 0)
    safe[:warmup] = False
    return open_, close, atr, safe


def _unwrap_frame(result: Any, stage: str) -> pd.DataFrame:
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, tuple):
        for item in result:
            if isinstance(item, pd.DataFrame):
                return item
    raise TypeError(f"{stage} did not return a dataframe")


def _normalise_bars(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{timeframe}: missing required bar columns: {missing}")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    if out["timestamp"].isna().any():
        raise ValueError(f"{timeframe}: invalid timestamps")
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["timeframe"] = timeframe
    return (
        out.sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )


def _set_safety_flags(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    out = df.copy()
    required = ["open", "high", "low", "close", "volume", "atr_14"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"{timeframe}: feature build missing safety inputs: {missing}")

    values = out[required].to_numpy(dtype=float)
    feature_safe = np.isfinite(values).all(axis=1) & (out["atr_14"].to_numpy(float) > 0)
    if "is_feature_row_safe" in out.columns:
        feature_safe &= pd.to_numeric(
            out["is_feature_row_safe"], errors="coerce"
        ).fillna(0).to_numpy() == 1
    out["is_feature_row_safe"] = feature_safe.astype("int8")

    confirmed = [
        "confirmed_structure_trend_code",
        "confirmed_bos_bull",
        "confirmed_bos_bear",
        "confirmed_choch_bull",
        "confirmed_choch_bear",
    ]
    missing = [c for c in confirmed if c not in out.columns]
    if missing:
        raise ValueError(f"{timeframe}: confirmed structure missing columns: {missing}")
    confirmed_values = out[confirmed].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    structure_safe = feature_safe & np.isfinite(confirmed_values).all(axis=1)
    if "confirmed_structure_row_safe" in out.columns:
        structure_safe &= pd.to_numeric(
            out["confirmed_structure_row_safe"], errors="coerce"
        ).fillna(0).to_numpy() == 1
    out["confirmed_structure_row_safe"] = structure_safe.astype("int8")
    return out


def build_feature_frame(
    bars_by_timeframe: Mapping[str, pd.DataFrame],
    base_timeframe: str,
    context_timeframes: list[str],
) -> pd.DataFrame:
    """Run P3 feature engineering and return one base-timeframe MTF feature frame."""
    timeframes = [base_timeframe] + list(context_timeframes)
    if len(set(timeframes)) != len(timeframes):
        raise ValueError("base and context timeframes must be unique")
    missing = [tf for tf in timeframes if tf not in bars_by_timeframe]
    if missing:
        raise ValueError(f"Missing input bars for timeframes: {missing}")

    engineered: dict[str, pd.DataFrame] = {}
    for tf in timeframes:
        if tf not in p3j.TIMEFRAME_SECONDS:
            raise ValueError(f"Unsupported timeframe: {tf}")
        frame = _normalise_bars(bars_by_timeframe[tf], tf)
        frame = p3ab.add_core_features(frame)
        frame = _unwrap_frame(p3f.add_advanced_indicators(frame), f"{tf} P3F")
        frame = _unwrap_frame(p3h.add_structure_features(frame, tf), f"{tf} P3H")
        frame = _unwrap_frame(p3h2.add_confirmed_structure(frame, tf), f"{tf} P3H2")
        engineered[tf] = _set_safety_flags(frame, tf)

    context_frames = {tf: engineered[tf] for tf in context_timeframes}
    aligned, _ = p3j.align_frames(
        engineered[base_timeframe],
        context_frames,
        context_timeframes,
        columns_by_context={tf: list(frame.columns) for tf, frame in context_frames.items()},
        base_timeframe=base_timeframe,
    )

    mtf_safe = pd.Series(True, index=aligned.index)
    for tf in context_timeframes:
        fresh = aligned[f"{tf}_available_at_timestamp"].notna()
        context_feature_safe = (
            pd.to_numeric(aligned[f"{tf}_is_feature_row_safe"], errors="coerce")
            .fillna(0)
            .astype(bool)
        )
        context_structure_safe = (
            pd.to_numeric(aligned[f"{tf}_confirmed_structure_row_safe"], errors="coerce")
            .fillna(0)
            .astype(bool)
        )
        aligned[f"{tf}_context_fresh"] = fresh.astype("int8")
        aligned[f"{tf}_context_feature_safe"] = context_feature_safe.astype("int8")
        aligned[f"{tf}_context_confirmed_structure_safe"] = context_structure_safe.astype("int8")
        mtf_safe &= fresh & context_feature_safe & context_structure_safe

    aligned["mtf_context_row_safe"] = mtf_safe.astype("int8")
    aligned = _unwrap_frame(
        p3k.compute_confluence(aligned, base_timeframe, context_timeframes),
        "P3K",
    )
    aligned = _unwrap_frame(p3l.compute_patterns(aligned, base_timeframe), "P3L")
    return aligned.sort_values("timestamp").reset_index(drop=True)


def to_market_data(df: pd.DataFrame, pipeline: "FeaturePipeline") -> MarketData:
    """Convert an engineered frame to the MarketData object consumed by PPO."""
    if pipeline.median is None or pipeline.scale is None:
        raise RuntimeError("FeaturePipeline must be fitted before preparing MarketData")
    feats = pipeline.transform(df)
    open_, close, atr, safe = extract_market(df, pipeline.warmup)
    return MarketData(feats, open_, close, atr, safe)


def build_market_data(
    bars_by_timeframe: Mapping[str, pd.DataFrame],
    base_timeframe: str,
    context_timeframes: list[str],
    train_start: int,
    train_stop: int,
    allowlist: list[str] | None = None,
    **pipeline_options: Any,
) -> tuple[MarketData, "FeaturePipeline", pd.DataFrame]:
    """Build P3 features, fit preprocessing on train rows, and prepare PPO input."""
    frame = build_feature_frame(bars_by_timeframe, base_timeframe, context_timeframes)
    if not 0 <= train_start < train_stop <= len(frame):
        raise ValueError(
            f"Invalid train range [{train_start}, {train_stop}) for {len(frame)} rows"
        )
    selected = load_selected_features() if allowlist is None else allowlist
    validate_selected_feature_columns(frame, selected)
    pipeline = FeaturePipeline(allowlist=selected, **pipeline_options)
    pipeline.fit_structure(frame, train_start, train_stop)
    if not pipeline.columns:
        raise ValueError("No model features survived training-only feature selection")
    pipeline.fit_scaler(frame, train_start, train_stop)
    return to_market_data(frame, pipeline), pipeline, frame


class FeaturePipeline:
    def __init__(self, allowlist: list[str] | None = None, clip: float = 5.0,
                 warmup: int = 300, max_nan_frac: float = 0.6,
                 corr_thresh: float = 0.999, indicator_min_nan: float = 0.001):
        if allowlist is not None and not allowlist:
            raise ValueError("allowlist must not be empty")
        self.allowlist = list(dict.fromkeys(allowlist)) if allowlist is not None else None
        self.clip, self.warmup = clip, warmup
        self.max_nan_frac, self.corr_thresh = max_nan_frac, corr_thresh
        self.indicator_min_nan = indicator_min_nan
        self.columns: list[str] = []
        self.nan_indicator_cols: list[str] = []
        self.median = self.scale = None
        self.report: dict[str, str] = {}

    @staticmethod
    def load_allowlist(path: str | None) -> list[str] | None:
        if not path:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return list((yaml.safe_load(f) or {}).get("features", [])) or None
        except FileNotFoundError:
            return None

    # -------------------------------------------------------------------------------
    def _candidates(self, df: pd.DataFrame):
        cand, excluded = [], {}
        allowlist = set(self.allowlist) if self.allowlist is not None else None
        for c in df.columns:
            if allowlist is not None and c not in allowlist:
                if not pd.api.types.is_numeric_dtype(df[c].dtype):
                    continue
                if exclusion_reason(c, df[c].dtype) is None:
                    excluded[c] = "not_in_allowlist"
                continue
            r = exclusion_reason(c, df[c].dtype)
            if r:
                excluded[c] = r
            else:
                cand.append(c)
        if self.allowlist is not None:
            available = set(cand)
            cand = [name for name in self.allowlist if name in available]
        return cand, excluded

    def _transform_col(self, df: pd.DataFrame, name: str) -> np.ndarray:
        prefix, base = split_prefix(name)
        s = pd.to_numeric(df[name], errors="coerce").astype("float64")
        if base in ATR_SCALED and f"{prefix}atr_14" in df.columns:
            atr = pd.to_numeric(df[f"{prefix}atr_14"], errors="coerce").astype("float64")
            s = s / atr.where(atr > 0)
        elif base == "atr_14" and f"{prefix}close" in df.columns:
            close = pd.to_numeric(df[f"{prefix}close"], errors="coerce").astype("float64")
            s = s / close.where(close > 0)
        if any(p in base for p in LOG_COUNT_PATTERNS):
            s = np.log1p(s.fillna(COUNT_SENTINEL).clip(0, COUNT_SENTINEL))
        a = s.to_numpy(copy=True)
        a[~np.isfinite(a)] = np.nan
        return a

    def _frame(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out: dict[str, np.ndarray] = {}
        for c in cols:
            if c in CYC_COLS:
                continue
            out[c] = self._transform_col(df, c)
        ts = pd.to_datetime(df["timestamp"], utc=True)
        hr = (ts.dt.hour + ts.dt.minute / 60.0).to_numpy()
        dow = ts.dt.dayofweek.to_numpy()
        out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
        out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
        frame = pd.DataFrame(out, index=df.index)
        return frame[[c for c in cols if c in frame.columns]] if cols else frame

    # -------------------------------------------------------------------------------
    def fit_structure(self, df: pd.DataFrame, lo: int, hi: int) -> "FeaturePipeline":
        """Decide WHICH columns survive, using train rows [lo, hi) only."""
        cand, excluded = self._candidates(df)
        cyclic = [
            name for name in CYC_COLS
            if self.allowlist is None or name in self.allowlist
        ]
        frame = self._frame(df, cand + cyclic)
        tr = frame.iloc[max(lo, self.warmup):hi]
        nanfrac = tr.isna().mean()
        keep = []
        for c in frame.columns:
            if nanfrac[c] > self.max_nan_frac:
                excluded[c] = "too_many_nan_in_train"
            elif tr[c].nunique(dropna=True) <= 1:
                excluded[c] = "constant_in_train"
            else:
                keep.append(c)
        sub = tr[keep].iloc[::3]
        sub = sub.fillna(sub.median())
        corr = np.nan_to_num(sub.corr().abs().to_numpy())
        dropped: set[int] = set()
        for i in range(len(keep)):
            if i in dropped:
                continue
            for j in np.where(corr[i, i + 1:] > self.corr_thresh)[0] + i + 1:
                if j not in dropped:
                    dropped.add(int(j))
                    excluded[keep[j]] = f"duplicate_of:{keep[i]}"
        self.columns = [c for k, c in enumerate(keep) if k not in dropped]
        self.nan_indicator_cols = [
            c for c in self.columns
            if nanfrac[c] > self.indicator_min_nan
            and (self.allowlist is None or f"{c}__isna" in self.allowlist)
        ]
        self.report = excluded
        return self

    def fit_for_feature_selection(
        self, df: pd.DataFrame, lo: int, hi: int
    ) -> "FeaturePipeline":
        self.fit_structure(df, lo, hi)
        return self.fit_scaler(df, lo, hi)

    def fit_scaler(self, df: pd.DataFrame, lo: int, hi: int) -> "FeaturePipeline":
        """Robust centre/scale from train rows only (median / IQR)."""
        frame = self._frame(df, self.columns)
        tr = frame.iloc[max(lo, self.warmup):hi].to_numpy(float)
        med = np.nanmedian(tr, axis=0)
        q75, q25 = np.nanpercentile(tr, 75, axis=0), np.nanpercentile(tr, 25, axis=0)
        scale = (q75 - q25) / 1.349
        std = np.nanstd(tr, axis=0)
        scale = np.where(scale < 1e-8, std, scale)
        scale = np.where(scale < 1e-8, 1.0, scale)
        self.median, self.scale = np.nan_to_num(med), scale
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.median is None or self.scale is None:
            raise RuntimeError("FeaturePipeline must be fitted before transform")
        frame = self._frame(df, self.columns)
        x = frame.to_numpy(float)
        nanmask = ~np.isfinite(x)
        z = (x - self.median) / self.scale
        z = np.clip(z, -self.clip, self.clip)
        z[nanmask] = 0.0
        if self.nan_indicator_cols:
            idx = [self.columns.index(c) for c in self.nan_indicator_cols]
            z = np.hstack([z, nanmask[:, idx].astype(float)])
        return z.astype(np.float32)

    @property
    def feature_names(self) -> list[str]:
        return list(self.columns) + [f"{c}__isna" for c in self.nan_indicator_cols]

    def to_state(self) -> dict[str, Any]:
        return {"columns": self.columns, "nan_indicator_cols": self.nan_indicator_cols,
                "median": self.median, "scale": self.scale, "clip": self.clip,
                "warmup": self.warmup, "report": self.report}

    @classmethod
    def from_state(cls, st: dict[str, Any]) -> "FeaturePipeline":
        p = cls(clip=st["clip"], warmup=st["warmup"])
        p.columns = list(st["columns"])
        p.nan_indicator_cols = list(st["nan_indicator_cols"])
        p.median = np.asarray(st["median"], dtype=np.float64)
        p.scale = np.asarray(st["scale"], dtype=np.float64)
        if (
            p.median.shape != (len(p.columns),)
            or p.scale.shape != (len(p.columns),)
            or not np.isfinite(p.median).all()
            or not np.isfinite(p.scale).all()
            or (p.scale <= 0).any()
        ):
            raise ValueError("Saved feature pipeline state has invalid scaler values")
        p.report = dict(st["report"])
        return p