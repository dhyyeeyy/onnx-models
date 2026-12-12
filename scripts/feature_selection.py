#!/usr/bin/env python3
"""
LightGBM embedded feature selection for the XAUUSD TFT-MTL upgrade.

Connects feature_pipeline.py to LightGBM training and picks features during model
training (embedded method), per walk-forward fold, with no look-ahead:

  per fold (expanding train window, purged + embargoed, strictly before the val block)
    1. FeaturePipeline.fit_for_feature_selection  -> all model-safe columns, median
       imputation + __isna indicators fitted on TRAIN rows only
    2. light filter (train rows only): zero-variance columns, then near-duplicates
    3. initial LightGBM fit with feature_fraction / min_gain_to_split / L1 / L2
       (early stopping on a purged tail of the train window, never on the val block)
    4. prune by cumulative GAIN importance, retrain on the reduced subset
    5. PERMUTATION importance of the reduced model on the untouched val block
    6. fold selection = features whose permutation importance is reliably > 0

  across folds
    7. stability selection: keep features selected in >= --stability of folds

Labels are triple-barrier labels built from the EA contract (TP / SL in ATR, max hold),
one set per direction (BUY, SELL). Entry is the NEXT bar open, a same-bar TP+SL hit
resolves to SL, timeout and SL are class 0, and --cost-price (spread + commission +
slippage, in price units) is charged once per trade so a "1" means a net win.

The holdout block is never read: no fold, scaler, imputer, or model touches it.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import p3ab_build_core_features as p3ab
from feature_pipeline import FeaturePipeline, build_feature_frame, extract_market, split_prefix

ISNA_SUFFIX = "__isna"


# ---------------------------------------------------------------------------------------
# Triple-barrier labels
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Barrier:
    direction: str  # "buy" | "sell"
    tp_atr: float
    sl_atr: float
    horizon: int  # bars on the base timeframe


def triple_barrier(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    cfg: Barrier,
    cost: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (label, outcome) per row.

    label:   1 = TP hit first, 0 = SL hit first or timeout, -1 = not labelable
    outcome: 1 = TP, -1 = SL, 0 = timeout (diagnostics only)

    Features at row t use the closed bar t, so the trade enters at open[t+1]. Barriers are
    scaled by ATR at t. Bars t+1 .. t+horizon are scanned. Bar prices are treated as BID:
    a long pays the spread on entry, a short pays it on exit (cost is charged once).
    """
    n = len(open_)
    h = cfg.horizon
    m = n - h
    label = np.full(n, -1, dtype=np.int8)
    outcome = np.zeros(n, dtype=np.int8)
    if m <= 0:
        return label, outcome

    atr_t = atr[:m]
    entry = open_[1:m + 1]
    ok = np.isfinite(atr_t) & (atr_t > 0) & np.isfinite(entry)

    if cfg.direction == "buy":
        px = entry + cost
        tp = px + cfg.tp_atr * atr_t
        sl = px - cfg.sl_atr * atr_t
    elif cfg.direction == "sell":
        tp = entry - cfg.tp_atr * atr_t - cost
        sl = entry + cfg.sl_atr * atr_t - cost
    else:
        raise ValueError(f"direction must be buy or sell, got {cfg.direction}")

    unresolved = ok.copy()
    result = np.zeros(m, dtype=np.int8)
    bad_window = np.zeros(m, dtype=bool)
    for k in range(1, h + 1):
        hi = high[k:k + m]
        lo = low[k:k + m]
        bad_window |= ~(np.isfinite(hi) & np.isfinite(lo))
        if cfg.direction == "buy":
            hit_sl, hit_tp = lo <= sl, hi >= tp
        else:
            hit_sl, hit_tp = hi >= sl, lo <= tp
        result[unresolved & hit_sl] = -1                 # SL wins a same-bar tie
        result[unresolved & hit_tp & ~hit_sl] = 1
        unresolved &= ~(hit_sl | hit_tp)

    valid = ok & ~bad_window
    lab = label[:m]
    lab[valid] = (result[valid] == 1).astype(np.int8)
    outcome[:m] = result
    return label, outcome


# ---------------------------------------------------------------------------------------
# Walk-forward folds (expanding window, purge + embargo, holdout never touched)
# ---------------------------------------------------------------------------------------
def build_folds(
    usable_end: int, initial_frac: float, n_folds: int, gap: int, warmup: int, min_train_rows: int
) -> list[tuple[int, int, int, int]]:
    """Return [(fold, train_hi, val_lo, val_hi)]. Train rows are < train_hi = val_lo - gap."""
    first_val = int(usable_end * initial_frac)
    val_len = (usable_end - first_val) // n_folds
    if val_len < 1:
        raise ValueError("Not enough rows for the requested number of folds")
    folds = []
    for k in range(n_folds):
        val_lo = first_val + k * val_len
        val_hi = usable_end if k == n_folds - 1 else val_lo + val_len
        train_hi = val_lo - gap
        if train_hi - warmup < min_train_rows:
            raise ValueError(
                f"Fold {k}: only {train_hi - warmup} train rows; lower --n-folds or "
                f"--initial-train-frac, or provide more history"
            )
        folds.append((k, train_hi, val_lo, val_hi))
    return folds


def time_split(idx: np.ndarray, es_frac: float, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Split time-ordered bar indices into core / early-stopping parts, purged by `gap` bars."""
    cut = int(len(idx) * (1.0 - es_frac))
    core_pos = np.flatnonzero(idx[:cut] < idx[cut] - gap)
    es_pos = np.arange(cut, len(idx))
    return core_pos, es_pos


# ---------------------------------------------------------------------------------------
# Light filtering
# ---------------------------------------------------------------------------------------
def light_filter(X: np.ndarray, corr_thresh: float, max_rows: int) -> tuple[np.ndarray, dict[str, int]]:
    """Drop zero-variance columns, then near-duplicates (|corr| > corr_thresh). Train rows only."""
    n_cols = X.shape[1]
    spread = np.ptp(X, axis=0)
    cols = np.flatnonzero(spread > 0)
    stats = {"input": n_cols, "constant": int(n_cols - len(cols)), "duplicate": 0}
    if len(cols) < 2:
        stats["kept"] = int(len(cols))
        return cols, stats

    step = max(1, len(X) // max_rows)
    sub = X[::step][:, cols].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs(np.atleast_2d(np.corrcoef(sub, rowvar=False)))
    corr = np.nan_to_num(corr)

    dropped = np.zeros(len(cols), dtype=bool)
    for i in range(len(cols)):
        if dropped[i]:
            continue
        dropped[np.flatnonzero(corr[i, i + 1:] > corr_thresh) + i + 1] = True
    keep = cols[~dropped]
    stats["duplicate"] = int(dropped.sum())
    stats["kept"] = int(len(keep))
    return keep, stats


# ---------------------------------------------------------------------------------------
# LightGBM helpers
# ---------------------------------------------------------------------------------------
def lgb_params(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    return dict(
        objective="binary",
        metric="binary_logloss",
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_data_in_leaf=args.min_data_in_leaf,
        feature_fraction=args.feature_fraction,   # column subsampling suppresses noisy features
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l1=args.lambda_l1,
        lambda_l2=args.lambda_l2,
        min_gain_to_split=args.min_gain_to_split,  # splits must earn their keep
        max_bin=255,
        num_threads=args.n_jobs,
        seed=seed,
        verbosity=-1,
        force_row_wise=True,
        deterministic=True,
    )


def fit_booster(Xc, yc, Xe, ye, params, num_rounds: int, patience: int):
    dtrain = lgb.Dataset(Xc, label=yc, free_raw_data=False)
    dval = lgb.Dataset(Xe, label=ye, reference=dtrain, free_raw_data=False)
    booster = lgb.train(
        params, dtrain, num_boost_round=num_rounds, valid_sets=[dval],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    best = booster.best_iteration if booster.best_iteration and booster.best_iteration > 0 \
        else booster.current_iteration()
    return booster, int(best)


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def eval_metrics(y: np.ndarray, p: np.ndarray, top_frac: float) -> dict[str, float]:
    k = max(1, int(len(p) * top_frac))
    top = np.argpartition(-p, k - 1)[:k]
    return {
        "logloss": logloss(y, p),
        "pr_auc": float(average_precision_score(y, p)),
        "base_rate": float(y.mean()),
        f"precision_top{int(top_frac * 100)}pct": float(y[top].mean()),
    }


def select_by_gain(gain: np.ndarray, coverage: float, max_features: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the top features covering `coverage` of total gain (zero-gain always dropped)."""
    total = float(gain.sum())
    if total <= 0:
        return np.array([], dtype=int), np.zeros_like(gain)
    share = gain / total
    order = np.argsort(-share)
    n_keep = int(np.searchsorted(np.cumsum(share[order]), coverage) + 1)
    keep = order[:min(n_keep, max_features)]
    keep = keep[share[keep] > 0]
    return np.sort(keep), share


def permutation_importance(booster, it: int, X: np.ndarray, y: np.ndarray, args, rng) -> tuple[np.ndarray, np.ndarray]:
    """Logloss increase when one column is shuffled, on out-of-sample rows."""
    if len(X) > args.perm_max_rows:
        pick = np.sort(rng.choice(len(X), args.perm_max_rows, replace=False))
        X, y = X[pick], y[pick]
    X = np.ascontiguousarray(X, dtype=np.float32)
    base = logloss(y, booster.predict(X, num_iteration=it, num_threads=args.n_jobs))
    imp = np.zeros((X.shape[1], args.perm_repeats))
    for j in range(X.shape[1]):
        col = X[:, j].copy()
        for r in range(args.perm_repeats):
            X[:, j] = col[rng.permutation(len(col))]
            imp[j, r] = logloss(y, booster.predict(X, num_iteration=it, num_threads=args.n_jobs)) - base
        X[:, j] = col
    return imp.mean(axis=1), imp.std(axis=1)


# ---------------------------------------------------------------------------------------
# One fold x one direction
# ---------------------------------------------------------------------------------------
def run_direction(
    Xtr: np.ndarray, ytr: np.ndarray, tr_idx: np.ndarray,
    Xva: np.ndarray, yva: np.ndarray,
    names: list[str], horizon: int, args: argparse.Namespace, seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    params = lgb_params(args, seed)

    # 1) light filtering (zero variance, near-duplicates) on train rows only
    keep, filt = light_filter(Xtr, args.corr_thresh, args.corr_max_rows)
    Xtr, Xva = Xtr[:, keep], Xva[:, keep]
    names = [names[i] for i in keep]

    core, es = time_split(tr_idx, args.es_frac, gap=horizon)
    if len(core) < args.min_rows or len(es) < args.min_rows // 4:
        raise RuntimeError("too few train rows after purge")

    # 2) initial fit, embedded suppression via feature_fraction / min_gain_to_split / L1 / L2
    b1, it1 = fit_booster(Xtr[core], ytr[core], Xtr[es], ytr[es], params, args.num_rounds, args.patience)
    full = eval_metrics(yva, b1.predict(Xva, num_iteration=it1, num_threads=args.n_jobs), args.top_frac)

    # 3) gain-based pruning, then retrain on the reduced subset
    keep2, share = select_by_gain(b1.feature_importance("gain", iteration=it1), args.gain_coverage, args.max_features)
    if len(keep2) == 0:
        raise RuntimeError("initial model found no split gain; nothing to select")
    Xtr2, Xva2 = Xtr[:, keep2], Xva[:, keep2]
    names2 = [names[i] for i in keep2]
    b2, it2 = fit_booster(Xtr2[core], ytr[core], Xtr2[es], ytr[es], params, args.num_rounds, args.patience)
    reduced = eval_metrics(yva, b2.predict(Xva2, num_iteration=it2, num_threads=args.n_jobs), args.top_frac)
    gain2 = b2.feature_importance("gain", iteration=it2)
    gain2 = gain2 / gain2.sum() if gain2.sum() > 0 else gain2

    # 4) permutation importance on the untouched validation block
    p_mean, p_std = permutation_importance(b2, it2, Xva2, yva, args, rng)
    selected = (p_mean > args.perm_min_delta) & (p_mean > args.perm_z * p_std)

    return {
        "names": names2,
        "gain_share": gain2,
        "perm_mean": p_mean,
        "perm_std": p_std,
        "selected": selected,
        "filter": filt,
        "n_after_gain": len(names2),
        "n_selected": int(selected.sum()),
        "iters": (it1, it2),
        "metrics_full": full,
        "metrics_reduced": reduced,
    }


# ---------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------
def load_bars(registry_path: Path, timeframes: list[str]) -> dict[str, pd.DataFrame]:
    registry = p3ab.load_yaml(registry_path)
    return {tf: p3ab.load_ohlcv_from_registry(tf, registry) for tf in timeframes}


def family_counts(names: list[str], base_tf: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for n in names:
        base = n[:-len(ISNA_SUFFIX)] if n.endswith(ISNA_SUFFIX) else n
        prefix, _ = split_prefix(base)
        key = prefix.rstrip("_") or base_tf
        counts[key] = counts.get(key, 0) + 1
    return counts


_QUIET = False


def log(*a, **k) -> None:
    """Progress logging; silenced with --quiet (final summary still prints)."""
    if not _QUIET:
        print(*a, **k)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--registry", type=Path, default=p3ab.REGISTRY_PATH)
    d.add_argument("--base-tf", default="M5")
    d.add_argument("--context-tfs", nargs="+", default=["M15", "H1", "H4"])
    d.add_argument("--allowlist", default=None, help="optional YAML allowlist (features: [...])")
    d.add_argument("--out-dir", type=Path, default=Path("reports/feature_selection"))
    d.add_argument("--quiet", action="store_true", help="suppress per-fold / progress printing (final summary only)")
    d.add_argument("--start-date", default="2021-01-01", help="first date used (inclusive, UTC)")
    d.add_argument("--end-date", default="2026-06-01", help="end date (exclusive, UTC); default = through 2026-05-31")
    d.add_argument("--warmup", type=int, default=300)

    lab = p.add_argument_group("labels (triple barrier, base-timeframe bars)")
    lab.add_argument("--buy-tp-atr", type=float, default=2.0)
    lab.add_argument("--buy-sl-atr", type=float, default=1.5)
    lab.add_argument("--buy-horizon", type=int, default=6)
    lab.add_argument("--sell-tp-atr", type=float, default=2.0)
    lab.add_argument("--sell-sl-atr", type=float, default=1.0)
    lab.add_argument("--sell-horizon", type=int, default=96, help="32 M15 bars = 96 M5 bars")
    lab.add_argument("--cost-price", type=float, default=0.30,
                     help="round-trip cost in price units (spread + commission + slippage); "
                          "default 0.30 = $0.30 per XAUUSD ounce, set this to your broker's real cost")

    s = p.add_argument_group("splits")
    s.add_argument("--holdout-start", default=None, help="ISO date; rows from here on are never read")
    s.add_argument("--holdout-frac", type=float, default=0.15, help="used if --holdout-start is not given")
    s.add_argument("--n-folds", type=int, default=5)
    s.add_argument("--initial-train-frac", type=float, default=0.4)
    s.add_argument("--embargo-bars", type=int, default=None, help="extra gap; default = max horizon")
    s.add_argument("--es-frac", type=float, default=0.15, help="tail of train window used for early stopping")
    s.add_argument("--min-rows", type=int, default=2000)
    s.add_argument("--min-val-positives", type=int, default=30)

    g = p.add_argument_group("lightgbm")
    g.add_argument("--feature-fraction", type=float, default=0.8)
    g.add_argument("--min-gain-to-split", type=float, default=0.02)
    g.add_argument("--learning-rate", type=float, default=0.03)
    g.add_argument("--num-leaves", type=int, default=31)
    g.add_argument("--min-data-in-leaf", type=int, default=200)
    g.add_argument("--lambda-l1", type=float, default=0.1)
    g.add_argument("--lambda-l2", type=float, default=1.0)
    g.add_argument("--num-rounds", type=int, default=2000)
    g.add_argument("--patience", type=int, default=100)
    g.add_argument("--n-jobs", type=int, default=-1)
    g.add_argument("--seed", type=int, default=42)

    sel = p.add_argument_group("selection")
    sel.add_argument("--corr-thresh", type=float, default=0.95)
    sel.add_argument("--corr-max-rows", type=int, default=40000)
    sel.add_argument("--gain-coverage", type=float, default=0.95, help="cumulative gain kept by the gain prune")
    sel.add_argument("--max-features", type=int, default=300)
    sel.add_argument("--perm-repeats", type=int, default=3)
    sel.add_argument("--perm-max-rows", type=int, default=30000)
    sel.add_argument("--perm-min-delta", type=float, default=0.0)
    sel.add_argument("--perm-z", type=float, default=1.0, help="importance must exceed z * std over repeats")
    sel.add_argument("--stability", type=float, default=0.6, help="min fraction of folds a feature is selected in")
    sel.add_argument("--top-frac", type=float, default=0.05, help="top-score fraction for the precision report")
    return p.parse_args()


def main() -> int:
    global _QUIET
    args = parse_args()
    _QUIET = args.quiet
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- features (built once; every feature is causal / live-safe by pipeline design) ----
    bars = load_bars(args.registry, [args.base_tf] + list(args.context_tfs))
    frame = build_feature_frame(bars, args.base_tf, list(args.context_tfs))
    # Restrict to the requested window AFTER features are built, so indicators / MTF context
    # at the window start still use real (earlier) history rather than a cold start.
    ts_all = pd.to_datetime(frame["timestamp"], utc=True)
    in_win = (ts_all >= pd.Timestamp(args.start_date, tz="UTC")) & (ts_all < pd.Timestamp(args.end_date, tz="UTC"))
    frame = frame.loc[in_win.to_numpy()].reset_index(drop=True)
    if len(frame) == 0:
        raise SystemExit(f"no rows between {args.start_date} and {args.end_date}")
    n = len(frame)
    open_, _close, atr, safe = extract_market(frame, args.warmup)
    high = frame["high"].to_numpy(float)
    low = frame["low"].to_numpy(float)
    print(f"[note] label cost = {args.cost_price} price units (set --cost-price to your real spread+slippage)")
    log(f"feature frame: rows={n} cols={frame.shape[1]} window=[{args.start_date}, {args.end_date})")

    cfgs = [
        Barrier("buy", args.buy_tp_atr, args.buy_sl_atr, args.buy_horizon),
        Barrier("sell", args.sell_tp_atr, args.sell_sl_atr, args.sell_horizon),
    ]
    max_h = max(c.horizon for c in cfgs)
    gap = max_h + (args.embargo_bars if args.embargo_bars is not None else max_h)

    # ---- holdout: excluded from everything; labels may not peek into it ----
    if args.holdout_start:
        ts = pd.to_datetime(frame["timestamp"], utc=True)
        holdout_idx = int(ts.searchsorted(pd.Timestamp(args.holdout_start, tz="UTC")))
    else:
        holdout_idx = int(n * (1.0 - args.holdout_frac))
    usable_end = holdout_idx - max_h
    log(f"holdout starts at row {holdout_idx}; usable rows < {usable_end}; purge+embargo gap = {gap} bars")

    # ---- labels ----
    labels: dict[str, np.ndarray] = {}
    eligible: dict[str, np.ndarray] = {}
    label_report: dict[str, Any] = {}
    row_ids = np.arange(n)
    for cfg in cfgs:
        y, outcome = triple_barrier(open_, high, low, atr, cfg, args.cost_price)
        ok = safe & (y >= 0) & (row_ids < usable_end)
        labels[cfg.direction], eligible[cfg.direction] = y, ok
        o = outcome[ok]
        label_report[cfg.direction] = {
            "tp_atr": cfg.tp_atr, "sl_atr": cfg.sl_atr, "horizon": cfg.horizon,
            "rows": int(ok.sum()), "tp_rate": float((o == 1).mean()),
            "sl_rate": float((o == -1).mean()), "timeout_rate": float((o == 0).mean()),
        }
        log(f"{cfg.direction}: {label_report[cfg.direction]}")

    folds = build_folds(usable_end, args.initial_train_frac, args.n_folds, gap, args.warmup, args.min_rows)
    allowlist = FeaturePipeline.load_allowlist(args.allowlist)

    records: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    done = {c.direction: 0 for c in cfgs}

    for fold, train_hi, val_lo, val_hi in folds:
        assert val_hi <= usable_end <= holdout_idx, "fold would touch the holdout"
        t_fold = time.time()
        pipe = FeaturePipeline(allowlist=allowlist, warmup=args.warmup)
        pipe.fit_for_feature_selection(frame, 0, train_hi)          # imputation fitted on train rows only
        X_all = pipe.transform(frame.iloc[:val_hi])
        names = pipe.feature_names
        if X_all.shape[1] != len(names):
            raise RuntimeError("pipeline matrix / feature_names mismatch")
        log(f"[fold {fold}] train<{train_hi} val=[{val_lo},{val_hi}) features={len(names)} "
              f"(transform {time.time() - t_fold:.0f}s)")

        for cfg in cfgs:
            ok = eligible[cfg.direction]
            tr_idx = np.flatnonzero(ok[:train_hi])
            va_idx = np.flatnonzero(ok[val_lo:val_hi]) + val_lo
            y = labels[cfg.direction].astype(np.float32)
            ytr, yva = y[tr_idx], y[va_idx]
            if yva.sum() < args.min_val_positives or (1 - yva).sum() < args.min_val_positives:
                log(f"[fold {fold}] {cfg.direction}: skipped (val positives={int(yva.sum())})")
                continue
            try:
                res = run_direction(
                    X_all[tr_idx], ytr, tr_idx, X_all[va_idx], yva,
                    names, cfg.horizon, args, seed=args.seed + 1000 * fold + (0 if cfg.direction == "buy" else 1),
                )
            except RuntimeError as exc:
                log(f"[fold {fold}] {cfg.direction}: skipped ({exc})")
                continue

            done[cfg.direction] += 1
            for i, name in enumerate(res["names"]):
                records.append({
                    "fold": fold, "direction": cfg.direction, "feature": name,
                    "gain_share": float(res["gain_share"][i]),
                    "perm_mean": float(res["perm_mean"][i]),
                    "perm_std": float(res["perm_std"][i]),
                    "selected": bool(res["selected"][i]),
                })
            fold_rows.append({
                "fold": fold, "direction": cfg.direction, "train_rows": len(tr_idx), "val_rows": len(va_idx),
                "features_in": len(names), "after_light_filter": res["filter"]["kept"],
                "constant_dropped": res["filter"]["constant"], "duplicates_dropped": res["filter"]["duplicate"],
                "after_gain_prune": res["n_after_gain"], "selected_in_fold": res["n_selected"],
                "iters_full": res["iters"][0], "iters_reduced": res["iters"][1],
                **{f"full_{k}": v for k, v in res["metrics_full"].items()},
                **{f"reduced_{k}": v for k, v in res["metrics_reduced"].items()},
            })
            r = res["metrics_reduced"]
            log(f"[fold {fold}] {cfg.direction}: {res['filter']['kept']} -> {res['n_after_gain']} -> "
                  f"{res['n_selected']} features | val logloss full={res['metrics_full']['logloss']:.4f} "
                  f"reduced={r['logloss']:.4f} PR-AUC={r['pr_auc']:.4f} (base {r['base_rate']:.3f})")

    if not records:
        raise SystemExit("No fold produced a selection; check data length, labels, and --min-val-positives")

    # ---- stability selection across folds ----
    rec = pd.DataFrame(records)
    agg = (
        rec.groupby(["direction", "feature"])
        .agg(folds_after_gain=("fold", "nunique"), folds_selected=("selected", "sum"),
             mean_gain_share=("gain_share", "mean"), mean_perm_importance=("perm_mean", "mean"))
        .reset_index()
    )
    agg["selection_frequency"] = agg.apply(lambda r: r["folds_selected"] / max(1, done[r["direction"]]), axis=1)
    agg["stable"] = agg["selection_frequency"] >= args.stability
    agg = agg.sort_values(["direction", "selection_frequency", "mean_perm_importance"], ascending=[True, False, False])

    per_direction = {
        d: agg[(agg.direction == d) & agg.stable]["feature"].tolist() for d in ("buy", "sell")
    }
    union_df = agg[agg.stable].groupby("feature")["mean_perm_importance"].max().sort_values(ascending=False)
    union = union_df.index.tolist()

    rec.to_csv(args.out_dir / "fold_feature_importance.csv", index=False)
    agg.to_csv(args.out_dir / "feature_stability.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(args.out_dir / "fold_summary.csv", index=False)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "lightgbm_embedded: light filter -> gain prune + retrain -> permutation importance -> fold stability",
        "base_timeframe": args.base_tf,
        "context_timeframes": list(args.context_tfs),
        "labels": label_report,
        "cost_price": args.cost_price,
        "holdout_start_row": holdout_idx,
        "folds_completed": done,
        "stability_threshold": args.stability,
        "lightgbm": {k: getattr(args, k) for k in (
            "feature_fraction", "min_gain_to_split", "learning_rate", "num_leaves", "min_data_in_leaf",
            "lambda_l1", "lambda_l2", "gain_coverage", "max_features")},
        "buy": per_direction["buy"],
        "sell": per_direction["sell"],
        "union": union,
        "counts": {"buy": len(per_direction["buy"]), "sell": len(per_direction["sell"]), "union": len(union)},
        "timeframe_mix_union": family_counts(union, args.base_tf),
        "notes": (
            "Names ending in __isna are missing-value indicators produced by FeaturePipeline; "
            "cyclic time columns are hour_sin/hour_cos/dow_sin/dow_cos. Fit the final pipeline on "
            "all pre-holdout rows and select these names by feature_names."
        ),
    }
    (args.out_dir / "selected_features.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== selection complete ===")
    print(f"buy={len(per_direction['buy'])} sell={len(per_direction['sell'])} union={len(union)} "
          f"| folds={done} | {time.time() - t0:.0f}s")
    print(f"timeframe mix (union): {payload['timeframe_mix_union']}")
    print(f"outputs: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())