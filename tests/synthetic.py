"""A fake but realistic daily market (GARCH-type volatility, fear premium in the VIX)."""
import numpy as np
import pandas as pd


def synthetic_market(start="2008-01-01", end="2025-12-31", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n = len(days)
    omega, alpha, beta = 0.04 ** 2 / 252 * 0.05, 0.10, 0.85        # long-run vol about 18 %
    h = np.empty(n)
    r = np.empty(n)
    h[0] = 0.18 ** 2 / 252
    for t in range(n):
        if t:
            shock = r[t - 1] ** 2 * (1.6 if r[t - 1] < 0 else 0.4)  # leverage effect
            h[t] = omega + alpha * shock + beta * h[t - 1] + 1.2e-6
        r[t] = 0.0003 + np.sqrt(h[t]) * rng.standard_t(6) / np.sqrt(1.5)
    vol = np.sqrt(h * 252)
    vix = 1.15 * (0.7 * vol + 0.3 * 0.18) + 0.01 * rng.standard_normal(n)
    vix3m = 1.12 * (0.4 * vol + 0.6 * 0.18)
    spy = 100 * np.exp(np.cumsum(r))
    df = pd.DataFrame({"spy": spy, "vix": np.abs(vix), "vix3m": vix3m}, index=days)
    df["ret"] = np.log(df.spy).diff()
    return df.dropna()
