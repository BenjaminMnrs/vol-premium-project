"""Deep hedging of a short straddle under transaction costs.

A small network chooses the hedge every day from (moneyness, time left, current
hedge, Black-Scholes delta, implied vol). It is trained to minimise CVaR 95 of
the seller's P&L, costs included.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config as C
from .simulation import simulate_heston

NORMAL = torch.distributions.Normal(0.0, 1.0)
METHODS = ["Black-Scholes", "5-delta band", "Network"]
ANALYTIC = ["Black-Scholes", "5-delta band", "Min-variance delta", "Whalley-Wilmott"]


# --- Black-Scholes in torch (zero rate) ---
def bs_d1(s, k, tau, vol):
    return (torch.log(s / k) + 0.5 * vol ** 2 * tau) / (vol * tau.sqrt())


def bs_delta(s, k, tau, vol):
    """Straddle delta."""
    return 2 * NORMAL.cdf(bs_d1(s, k, tau, vol)) - 1


def bs_price(s, k, tau, vol):
    """Straddle price."""
    d1 = bs_d1(s, k, tau, vol)
    d2 = d1 - vol * tau.sqrt()
    return s * (2 * NORMAL.cdf(d1) - 1) - k * (2 * NORMAL.cdf(d2) - 1)


# --- The network ---
class HedgeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 1), nn.Tanh(),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def features(s, k, tau, vol, previous, delta):
    """Same inputs in research, in the backtest and in the plots."""
    return torch.stack(
        [torch.log(s / k) / (vol * tau.sqrt()), tau / C.TAU_MAX, previous, delta, vol / 0.2],
        dim=-1,
    )


# --- Hedging and P&L ---
def straddle_vega(s, k, tau, vol):
    return 2 * s * torch.exp(-0.5 * bs_d1(s, k, tau, vol) ** 2) / np.sqrt(2 * np.pi) * tau.sqrt()


def straddle_gamma(s, k, tau, vol):
    return 2 * torch.exp(-0.5 * bs_d1(s, k, tau, vol) ** 2) / np.sqrt(2 * np.pi) / (s * vol * tau.sqrt())


def min_variance_delta(s, k, tau, vol):
    """Black-Scholes delta + vega x expected move of implied vol per unit move of the index.

    In Heston, implied^2 = theta + (v - theta) f(tau) with f = (1 - e^{-kappa tau}) / (kappa tau),
    and dv is correlated with dS: regressing d(implied) on dS gives f rho xi / (2 implied S).
    """
    x = (C.KAPPA * tau).clamp(min=1e-8)
    f = (1 - torch.exp(-x)) / x
    dvol_ds = f * C.RHO * C.XI / (2 * vol * s)
    return bs_delta(s, k, tau, vol) + straddle_vega(s, k, tau, vol) * dvol_ds


def hedge_positions(paths, implied, strike, days, method, net=None, band=C.BAND, cost_bp=0.0,
                    risk_aversion=1.0):
    """Hedge (in units of underlying per straddle) held each day, 0 after expiry.

    Whalley-Wilmott (1997): do nothing while the hedge stays within
    +/- (3 lambda S Gamma^2 / (2 gamma))^(1/3) of the target, else move to the band edge.
    Here the target is the min-variance delta, the best analytic hedge available.
    """
    n = paths.shape[0]
    previous = torch.zeros(n)
    positions = []
    for k in range(C.MAX_DAYS):
        active = k < days
        tau = ((days - k) * C.DT).clamp(min=C.DT)
        s, vol = paths[:, k], implied[:, k].clamp(min=0.02)
        delta = bs_delta(s, strike, tau, vol)
        if method == "Black-Scholes":
            new = delta
        elif method == "5-delta band":
            move = (delta - previous).abs() > band
            new = torch.where(move | (k == 0), delta, previous)
        elif method == "Min-variance delta":
            new = min_variance_delta(s, strike, tau, vol)
        elif method == "Whalley-Wilmott":
            target = min_variance_delta(s, strike, tau, vol)
            gamma = straddle_gamma(s, strike, tau, vol)
            half = (1.5 * cost_bp / 10_000 * s * gamma ** 2 / risk_aversion) ** (1 / 3)
            new = torch.max(torch.min(previous, target + half), target - half)
        else:
            new = net(features(s, strike, tau, vol, previous, delta))
        new = torch.where(active, new, torch.zeros_like(new))
        positions.append(new)
        previous = new
    return torch.stack(positions, dim=1)


def seller_pnl(paths, implied, strike, days, positions, cost_bp):
    """Straddle seller P&L in index points (index = 100 at start), and costs paid.

    premium - payoff at expiry + hedge gains - proportional trading costs
    (the last trade is the hedge unwind at expiry).
    """
    cost = cost_bp / 10_000
    final = paths.gather(1, days[:, None]).squeeze(1)
    premium = bs_price(paths[:, 0], strike, days * C.DT, implied[:, 0])
    hedge = (positions * (paths[:, 1:] - paths[:, :-1])).sum(dim=1)
    held = torch.cat([torch.zeros(len(paths), 1), positions, torch.zeros(len(paths), 1)], 1)
    trades = (held[:, 1:] - held[:, :-1]).abs()
    fees = cost * (trades * paths).sum(dim=1)
    return premium - (final - strike).abs() + hedge - fees, fees


def cvar(pnl, alpha=C.ALPHA) -> float:
    """Mean loss of the worst (1 - alpha) share of scenarios."""
    losses = np.sort(-np.asarray(pnl))
    return float(losses[int(alpha * len(losses)):].mean())


# --- Training ---
def train(cost_bp, steps=C.TRAIN_STEPS, batch=C.BATCH, log=None):
    """Fresh simulated scenarios at every step: nothing can be memorised."""
    net, w = HedgeNet(), torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam(list(net.parameters()) + [w], lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        sample = simulate_heston(batch)
        pnl, _ = seller_pnl(*sample, hedge_positions(*sample, "Network", net), cost_bp)
        loss = w + torch.relu(-pnl - w).mean() / (1 - C.ALPHA)   # Rockafellar-Uryasev CVaR
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if log and (step + 1) % 100 == 0:
            log(f"  {cost_bp} bp: step {step + 1}/{steps}, CVaR loss {loss.item():.3f}")
    return net.eval()


def train_all(costs=C.COSTS_BP, log=print):
    torch.manual_seed(C.TRAIN_SEED)
    np.random.seed(C.TRAIN_SEED)
    return {c: train(c, log=log) for c in costs}


# --- Evaluation ---
def evaluate(sample, net, cost_bp):
    """Summary table rows and per-scenario P&L for the three methods."""
    rows, pnls = [], {}
    with torch.no_grad():
        for m in METHODS:
            pnl, fees = seller_pnl(*sample, hedge_positions(*sample, m, net), cost_bp)
            pnls[m] = pnl.numpy()
            rows.append({"cost_bp": cost_bp, "method": m,
                         "mean_pnl": pnl.mean().item(), "std": pnl.std().item(),
                         "cvar95": cvar(pnl), "costs_paid": fees.mean().item()})
    return rows, pnls


def evaluate_table(sample, nets):
    return pd.DataFrame([r for c, net in nets.items() for r in evaluate(sample, net, c)[0]])


def save(net, path):
    torch.save(net.state_dict(), path)


def load(path):
    net = HedgeNet()
    net.load_state_dict(torch.load(path))
    return net.eval()
