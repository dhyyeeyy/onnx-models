"""PPO (clipped) with GAE. Rollouts are fixed-length episodes (n_steps == ep_len), so there are
no mid-rollout resets; the final state is bootstrapped with the critic."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from trading_env import MarketData, VecTradingEnv


@dataclass
class PPOConfig:
    n_envs: int = 16
    n_steps: int = 256
    gamma: float = 0.97
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    ent_start: float = 0.02
    ent_end: float = 0.003
    vf_coef: float = 0.5
    max_grad: float = 0.5
    target_kl: float = 0.03


class PPOTrainer:
    def __init__(self, policy, data: MarketData, window: int, cfg: PPOConfig, device):
        self.policy, self.cfg, self.device, self.window = policy, cfg, device, window
        self.feats = torch.as_tensor(data.feats, device=device)
        self.off = torch.arange(-window + 1, 1, device=device)
        self.opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    def gather(self, t) -> torch.Tensor:
        t = torch.as_tensor(t, device=self.device, dtype=torch.long)
        return self.feats[t[:, None] + self.off[None, :]]

    @torch.no_grad()
    def collect(self, env: VecTradingEnv):
        cfg, dev = self.cfg, self.device
        assert env.ep_len >= cfg.n_steps, "ep_len must be >= n_steps"
        env.reset()
        T, N = cfg.n_steps, env.n
        ts = np.zeros((T, N), np.int64)
        ports = np.zeros((T, N, env.PORT_DIM), np.float32)
        acts = torch.zeros((T, N), dtype=torch.long, device=dev)
        logps = torch.zeros((T, N), device=dev)
        vals = torch.zeros((T + 1, N), device=dev)
        rews = torch.zeros((T, N), device=dev)
        for s in range(T):
            ts[s], ports[s] = env.t, env.port_obs()
            logits, v = self.policy(self.gather(ts[s]), torch.as_tensor(ports[s], device=dev))
            dist = Categorical(logits=logits)
            a = dist.sample()
            acts[s], logps[s], vals[s] = a, dist.log_prob(a), v
            r, *_ = env.step(a.cpu().numpy())
            rews[s] = torch.as_tensor(r, device=dev)
        _, vals[T] = self.policy(self.gather(env.t), torch.as_tensor(env.port_obs(), device=dev))
        adv = torch.zeros((T, N), device=dev)
        last = 0.0
        for s in reversed(range(T)):
            delta = rews[s] + cfg.gamma * vals[s + 1] - vals[s]
            last = delta + cfg.gamma * cfg.lam * last
            adv[s] = last
        ret = adv + vals[:T]
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        batch = {"t": torch.as_tensor(ts.reshape(-1), device=dev),
                 "port": torch.as_tensor(ports.reshape(T * N, -1), device=dev),
                 "a": flat(acts), "logp": flat(logps), "adv": flat(adv), "ret": flat(ret)}
        batch["mean_reward"] = rews.mean().item()
        return batch

    def update(self, batch, ent_coef: float):
        cfg = self.cfg
        B = batch["a"].shape[0]
        adv = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)
        stats = {"pi": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0, "n": 0}
        stop = False
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=self.device)
            for i in range(0, B, cfg.minibatch):
                idx = perm[i:i + cfg.minibatch]
                logits, v = self.policy(self.gather(batch["t"][idx]), batch["port"][idx])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(batch["a"][idx])
                ratio = torch.exp(logp - batch["logp"][idx])
                a_ = adv[idx]
                pi_loss = -torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_).mean()
                v_loss = F.smooth_l1_loss(v, batch["ret"][idx])
                ent = dist.entropy().mean()
                loss = pi_loss + cfg.vf_coef * v_loss - ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad)
                self.opt.step()
                kl = (batch["logp"][idx] - logp).mean().item()
                for k, x in (("pi", pi_loss), ("v", v_loss), ("ent", ent)):
                    stats[k] += x.item()
                stats["kl"] += kl
                stats["n"] += 1
                if kl > 1.5 * cfg.target_kl:
                    stop = True
                    break
            if stop:
                break
        n = max(1, stats.pop("n"))
        return {k: v / n for k, v in stats.items()}