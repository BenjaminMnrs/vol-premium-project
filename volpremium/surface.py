"""Implied volatility surface from a listed option chain, fitted with raw SVI.

Steps for each expiry:
1. keep two-sided quotes, take mid prices;
2. infer the forward from put-call parity near the money (no dividend guess);
3. compute Black implied vols from out-of-the-money options only;
4. fit raw SVI to total implied variance w(k) = sigma^2 T, k = log(K / F);
5. check the fitted surface for butterfly and calendar arbitrage.
"""
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .options import black_implied_vol

MAX_REL_SPREAD = 0.5      # drop quotes whose bid-ask is more than 50 % of the mid
MIN_POINTS = 8            # need at least this many vols to fit an expiry


# --- Raw SVI (Gatheral, 2004) ---
def svi_total_variance(k, a, b, rho, m, sigma):
    """w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))."""
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + sigma * sigma))


def svi_derivatives(k, a, b, rho, m, sigma):
    x = k - m
    root = np.sqrt(x * x + sigma * sigma)
    w = a + b * (rho * x + root)
    w1 = b * (rho + x / root)
    w2 = b * sigma * sigma / root ** 3
    return w, w1, w2


def durrleman_g(k, params):
    """Butterfly-arbitrage condition: the implied density is >= 0 iff g(k) >= 0."""
    w, w1, w2 = svi_derivatives(k, *params)
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(k, w, weights=None):
    """Least-squares raw SVI fit, constrained so that w stays non-negative."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    weights = np.ones_like(w) if weights is None else np.asarray(weights, float)
    atm = float(np.interp(0.0, np.sort(k), w[np.argsort(k)]))
    x0 = [max(atm * 0.5, 1e-6), 0.1, -0.5, 0.0, 0.1]
    lower = [-1.0, 1e-6, -0.999, -1.0, 1e-4]
    upper = [1.0, 5.0, 0.999, 1.0, 2.0]

    def residuals(p):
        a, b, rho, m, sigma = p
        floor = a + b * sigma * np.sqrt(1 - rho * rho)       # minimum of w(k)
        penalty = 100 * min(floor, 0.0)
        return np.append(weights * (svi_total_variance(k, *p) - w), penalty)

    result = least_squares(residuals, x0, bounds=(lower, upper), max_nfev=5000)
    return tuple(result.x)


# --- From quotes to a surface ---
@dataclass
class Slice:
    expiry: pd.Timestamp
    years: float
    forward: float
    points: pd.DataFrame          # strike, k, iv, kind
    params: tuple                 # raw SVI


def infer_forward(df, spot, years, discount):
    """Median of K + (C - P) / D over strikes within 5 % of spot."""
    near = df[(df.strike / spot - 1).abs() < 0.05]
    if near.empty:
        near = df.iloc[(df.strike - spot).abs().argsort()[:5]]
    return float(np.median(near.strike + (near.call_mid - near.put_mid) / discount))


def build_slice(expiry, calls, puts, spot, years, rate):
    """One expiry: calls and puts DataFrames with columns strike, bid, ask."""
    def mids(x, name):
        x = x[(x.bid > 0) & (x.ask > x.bid)].copy()
        x[f"{name}_mid"] = (x.bid + x.ask) / 2
        x[f"{name}_rel"] = (x.ask - x.bid) / x[f"{name}_mid"]
        return x[["strike", f"{name}_mid", f"{name}_rel"]]

    df = pd.merge(mids(calls, "call"), mids(puts, "put"), on="strike", how="outer").sort_values("strike")
    both = df.dropna()
    if len(both) < 3 or years <= 0:
        return None
    discount = np.exp(-rate * years)
    forward = infer_forward(both, spot, years, discount)

    # Out-of-the-money side only: puts below the forward, calls above
    use_call = df.strike >= forward
    price = np.where(use_call, df.call_mid, df.put_mid)
    rel = np.where(use_call, df.call_rel, df.put_rel)
    iv = black_implied_vol(price, forward, df.strike.to_numpy(), years, discount, use_call.to_numpy())
    pts = pd.DataFrame({"strike": df.strike.to_numpy(), "k": np.log(df.strike.to_numpy() / forward),
                        "iv": iv, "rel_spread": rel,
                        "kind": np.where(use_call, "call", "put")})
    pts = pts[np.isfinite(pts.iv) & (pts.rel_spread <= MAX_REL_SPREAD) & (pts.iv > 0.01) & (pts.iv < 3)]
    atm_iv = float(np.interp(0.0, pts.k, pts.iv)) if len(pts) else 0.2
    pts = pts[pts.k.abs() <= 4 * atm_iv * np.sqrt(years) + 0.05]
    if len(pts) < MIN_POINTS:
        return None
    w = pts.iv.to_numpy() ** 2 * years
    params = fit_svi(pts.k.to_numpy(), w, weights=1 / np.maximum(pts.rel_spread.to_numpy(), 0.02))
    return Slice(pd.Timestamp(expiry), years, forward, pts.reset_index(drop=True), params)


def surface_grid(slices: List[Slice], k_grid=None):
    """Fitted implied vols on a (maturity x log-moneyness) grid, plus arbitrage flags."""
    k_grid = np.linspace(-0.25, 0.15, 81) if k_grid is None else k_grid
    years = np.array([s.years for s in slices])
    w = np.stack([svi_total_variance(k_grid, *s.params) for s in slices])
    iv = np.sqrt(np.maximum(w, 0) / years[:, None])
    butterfly = np.stack([durrleman_g(k_grid, s.params) < -1e-6 for s in slices])
    calendar = np.vstack([np.zeros(len(k_grid), bool), np.diff(w, axis=0) < -1e-6])
    return k_grid, years, iv, butterfly, calendar


def fit_errors(slices: List[Slice]) -> pd.DataFrame:
    rows = []
    for s in slices:
        fitted = np.sqrt(svi_total_variance(s.points.k.to_numpy(), *s.params) / s.years)
        err = fitted - s.points.iv.to_numpy()
        rows.append({"expiry": s.expiry.date(), "days": round(s.years * 365),
                     "forward": s.forward, "points": len(s.points),
                     "atm_iv": float(np.sqrt(svi_total_variance(0.0, *s.params) / s.years)),
                     "rmse_vol_pts": 100 * float(np.sqrt(np.mean(err ** 2)))})
    return pd.DataFrame(rows)


def fetch_chain(ticker="SPY", min_days=7, max_days=400, max_expiries=12, rate=None):
    """Live option chain from Yahoo Finance -> list of fitted slices, spot, rate."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    if rate is None:
        irx = yf.Ticker("^IRX").history(period="5d")["Close"]
        rate = float(irx.iloc[-1]) / 100 if len(irx) else 0.04
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    expiries = [pd.Timestamp(e) for e in tk.options]
    expiries = [e for e in expiries if min_days <= (e - today).days <= max_days]
    if len(expiries) > max_expiries:   # spread the chosen expiries along the curve
        idx = np.unique(np.round(np.linspace(0, len(expiries) - 1, max_expiries)).astype(int))
        expiries = [expiries[i] for i in idx]
    slices: Dict[pd.Timestamp, Slice] = {}
    for e in expiries:
        chain = tk.option_chain(e.strftime("%Y-%m-%d"))
        years = ((e + pd.Timedelta(hours=16)) - today).total_seconds() / (365 * 86400)
        s = build_slice(e, chain.calls, chain.puts, spot, years, rate)
        if s is not None:
            slices[e] = s
    return list(slices.values()), spot, rate


def demo_chain(spot=600.0, rate=0.04, div=0.013, seed=0):
    """Synthetic SVI market for offline testing of the dashboard. Clearly not real data."""
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.now().normalize()
    slices = []
    for days in (14, 30, 45, 63, 91, 126, 182, 273, 365):
        years = days / 365
        forward = spot * np.exp((rate - div) * years)
        atm_w = (0.15 + 0.03 * np.sqrt(years)) ** 2 * years
        params = (atm_w * 0.6, 0.12 * np.sqrt(years) + 0.02, -0.65, 0.01, 0.12 * np.sqrt(years) + 0.02)
        strikes = np.arange(round(spot * 0.7 / 5) * 5, spot * 1.2, 5.0)
        k = np.log(strikes / forward)
        vol = np.sqrt(np.maximum(svi_total_variance(k, *params), 1e-6) / years) * (1 + 0.005 * rng.standard_normal(len(k)))
        d = np.exp(-rate * years)
        from .options import black_price

        def quotes(is_call):
            mid = black_price(forward, strikes, years, vol, d, is_call)
            half = np.maximum(0.01, 0.015 * mid)
            return pd.DataFrame({"strike": strikes, "bid": mid - half, "ask": mid + half})

        s = build_slice(today + pd.Timedelta(days=days), quotes(True), quotes(False), spot, years, rate)
        if s is not None:
            slices.append(s)
    return slices, spot, rate
