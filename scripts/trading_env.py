from __future__ import annotations

import numpy as np


class MarketData:
    def __init__(self, feats, open_, close, atr, safe):
        self.feats = np.ascontiguousarray(feats, dtype=np.float32)
        self.open, self.close = open_.astype(float), close.astype(float)
        good = np.isfinite(atr) & (atr > 0)
        self.atr = np.where(good, atr, np.nanmedian(atr[good])).astype(float)
        self.safe = safe.astype(bool)
        self.T = len(open_)


class VecTradingEnv:
    POS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    N_ACTIONS = 5
    PORT_DIM = 6

    def __init__(self, data: MarketData, lo: int, hi: int, n_envs: int, ep_len: int,
                 window: int, cost: float, reward_clip: float = 5.0,
                 start_weights: np.ndarray | None = None, seed: int = 0):
        self.data, self.n, self.cost, self.rc = data, n_envs, cost, reward_clip
        self.lo = max(lo, window - 1)
        self.hi = min(hi, data.T - 2)
        if self.hi - self.lo < 10:
            raise ValueError(f"segment too short: lo={self.lo} hi={self.hi}")
        self.ep_len = min(ep_len, self.hi - self.lo)
        self.cand = np.arange(self.lo, self.hi - self.ep_len + 1)
        self.rng = np.random.default_rng(seed)
        self.p = None
        if start_weights is not None:
            w = np.nan_to_num(start_weights[self.cand])
            if w.sum() > 0:
                self.p = w / w.sum()

    def reset(self, starts=None):
        t = self.rng.choice(self.cand, size=self.n, p=self.p) if starts is None else np.asarray(starts)
        self.t = t.astype(np.int64)
        z = np.zeros(self.n)
        self.pos, self.ef, self.es, self.hold = z.copy(), z.copy(), z.copy(), z.copy()
        self.eq, self.peak, self.tpnl = z.copy(), z.copy(), z.copy()
        return self.t

    def port_obs(self) -> np.ndarray:
        dd = self.eq - self.peak
        return np.stack([
            self.pos, np.clip(self.ef * 3, -3, 3), np.clip(self.es * 30, -3, 3),
            np.log1p(self.hold) / 5, np.clip(dd / 10, -3, 0), np.clip(self.tpnl / 5, -3, 3),
        ], 1).astype(np.float32)

    def step(self, a: np.ndarray):
        d, t = self.data, self.t
        target = np.where(d.safe[t], self.POS[a], 0.0)
        dpos = target - self.pos
        fill, nxt = d.open[t + 1], d.open[t + 2]
        pnl = target * (nxt - fill)
        cost = self.cost * np.abs(dpos)
        r = np.clip((pnl - cost) / d.atr[t], -self.rc, self.rc)
        same = (np.sign(target) == np.sign(self.pos)) & (target != 0)
        self.tpnl = np.where(same, self.tpnl + r, np.where(target != 0, r, 0.0))
        self.hold = np.where(target != 0, np.where(same, self.hold + 1, 1), 0)
        self.ef += 0.1 * (r - self.ef)
        self.es += 0.01 * (r - self.es)
        self.eq += r
        self.peak = np.maximum(self.peak, self.eq)
        self.pos, self.t = target, t + 1
        return r.astype(np.float32), pnl, cost, fill