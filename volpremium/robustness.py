"""Is the hedging network worth it? Analytic rivals, several seeds, confidence intervals, holdout.

Pre-registered criterion: the network is justified at a given cost only if, on the 2021-2025
holdout, its CVaR 95 is lower than that of the best analytic hedge (picked on simulation),
with a block-bootstrap 95 % confidence interval of the difference entirely below zero.
"""
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import deep_hedging as dh
from .simulation import simulate_heston

SEEDS = [0, 1, 2, 3, 4]          # seed 0 = the networks of Part 2
GAMMA_GRID = np.logspace(-2, 4, 13)
BOOTSTRAP, BLOCK = 2000, 6       # resamples, block length in months
PERIODS = {"2012-2020": ("2012-01-01", "2020-12-31"), "2021-2025": ("2021-01-01", "2025-12-31")}


def train_seed(cost_bp, seed, log=None):
    torch.manual_seed(1000 + seed)
    np.random.seed(1000 + seed)
    return dh.train(cost_bp, log=log)


def tune_whalley_wilmott(cost_bp, n=20_000, seed=123):
    """Risk aversion chosen on simulated markets only, like the network's training."""
    torch.manual_seed(seed)
    sample = simulate_heston(n)
    scores = {}
    with torch.no_grad():
        for g in GAMMA_GRID:
            pos = dh.hedge_positions(*sample, "Whalley-Wilmott", cost_bp=cost_bp, risk_aversion=g)
            scores[g] = dh.cvar(dh.seller_pnl(*sample, pos, cost_bp)[0])
    return min(scores, key=scores.get), scores


def pnl_by_method(sample, nets, cost_bp, gamma):
    """Per-window P&L for analytic hedges and for each network seed."""
    out = {}
    with torch.no_grad():
        for m in dh.ANALYTIC:
            pos = dh.hedge_positions(*sample, m, cost_bp=cost_bp, risk_aversion=gamma)
            out[m] = dh.seller_pnl(*sample, pos, cost_bp)[0].numpy()
        for i, net in enumerate(nets):
            out[f"Network seed {i}"] = dh.seller_pnl(*sample, dh.hedge_positions(*sample, "Network", net),
                                                     cost_bp)[0].numpy()
    out["Network (mean of seeds)"] = np.mean([out[f"Network seed {i}"] for i in range(len(nets))], axis=0)
    return pd.DataFrame(out)


def block_bootstrap_diff(a, b, stat, reps=BOOTSTRAP, block=BLOCK, seed=0):
    """Paired moving-block bootstrap of stat(a) - stat(b). Returns (estimate, low, high)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    starts = np.arange(n - block + 1)
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block + 1)])[:n]
        diffs.append(stat(a[idx]) - stat(b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return stat(a) - stat(b), lo, hi
