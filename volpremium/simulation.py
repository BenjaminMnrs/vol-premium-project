"""Simulated markets used to train the hedging network."""
import numpy as np
import torch

from . import config as C


def heston_implied(v: torch.Tensor, tau: torch.Tensor, kappa=C.KAPPA, theta=C.THETA) -> torch.Tensor:
    """'Fair' volatility over the remaining life: the expected average variance."""
    x = (kappa * tau).clamp(min=1e-8)
    return (theta + (v - theta) * (1 - torch.exp(-x)) / x).clamp(min=1e-6).sqrt()


def simulate_heston(n: int, kappa=C.KAPPA, theta=C.THETA, xi=C.XI, rho=C.RHO,
                    vol0_range=C.VOL0_RANGE):
    """Price paths, implied vol, strike and maturity (in days) for n scenarios.

    Full-truncation Euler scheme with C.SUBSTEPS steps per trading day.
    Returns (paths, implied, strike, days); paths start at 100.
    """
    log_vol0 = torch.empty(n).uniform_(*np.log(vol0_range))
    v = torch.exp(2 * log_vol0)
    log_s = torch.zeros(n)
    prices, variances = [torch.full((n,), 100.0)], [v]
    h = C.DT / C.SUBSTEPS
    for _ in range(C.MAX_DAYS):
        for _ in range(C.SUBSTEPS):
            z1, z2 = torch.randn(n), torch.randn(n)
            zv = rho * z1 + (1 - rho ** 2) ** 0.5 * z2
            vp = v.clamp(min=0)
            log_s = log_s - 0.5 * vp * h + (vp * h).sqrt() * z1
            v = v + kappa * (theta - vp) * h + xi * (vp * h).sqrt() * zv
        prices.append(100 * torch.exp(log_s))
        variances.append(v.clamp(min=0))
    paths = torch.stack(prices, dim=1)
    var = torch.stack(variances, dim=1)
    days = torch.randint(C.MIN_DAYS, C.MAX_DAYS + 1, (n,))
    strike = 100 * (1 + 0.01 * (2 * torch.rand(n) - 1))   # nearest listed strike, within 1 %
    tau = (days[:, None] - torch.arange(C.MAX_DAYS + 1)[None, :]).clamp(min=0) * C.DT
    implied = heston_implied(var, tau, kappa, theta)
    return paths, implied, strike, days
