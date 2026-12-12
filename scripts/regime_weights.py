from __future__ import annotations

import numpy as np
import pandas as pd


def regime_vectors(close: np.ndarray, atr: np.ndarray, window: int = 96, long: int = 960) -> np.ndarray:
    c = pd.Series(close)
    lr = np.log(c).diff()
    vol = lr.rolling(window, min_periods=window).std()
    vol_long = lr.rolling(long, min_periods=window).std()
    eff = lr.rolling(window).sum().abs() / lr.abs().rolling(window).sum().replace(0, np.nan)
    drift = lr.rolling(window).sum() / (vol * np.sqrt(window)).replace(0, np.nan)
    ac1 = lr.rolling(window).corr(lr.shift(1))
    atr_pct = pd.Series(atr) / c
    z = pd.concat([np.log(vol), eff, np.log(vol / vol_long), drift, ac1, np.log(atr_pct)], axis=1)
    return z.to_numpy(float)


def start_weights(close, atr, lo: int, hi: int, target_len: int = 480,
                  uniform_mix: float = 0.3, recency_tau: float | None = None) -> np.ndarray:
    """Per-bar sampling weight over [0, T); non-zero only inside the train window [lo, hi)."""
    Z = regime_vectors(close, atr)
    tr = Z[lo:hi]
    mu, sd = np.nanmean(tr, 0), np.nanstd(tr, 0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Zs = (Z - mu) / sd
    target = np.nanmean(Zs[max(lo, hi - target_len):hi], axis=0)
    d = np.linalg.norm(np.nan_to_num(Zs - target, nan=3.0), axis=1)
    h = np.nanmedian(d[lo:hi]) + 1e-9
    w = np.exp(-0.5 * (d / h) ** 2)
    if recency_tau:
        w = w * np.exp(-(hi - np.arange(len(w))) / recency_tau)
    out = np.zeros(len(w))
    seg = w[lo:hi]
    seg = seg / (seg.sum() + 1e-12)
    out[lo:hi] = uniform_mix / (hi - lo) + (1 - uniform_mix) * seg
    return out