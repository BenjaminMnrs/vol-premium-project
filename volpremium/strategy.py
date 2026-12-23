"""Selling one-month SPY straddles, with or without a volatility-forecast filter.

Each month (every 21 trading days) the strategy may sell a one-month at-the-money
straddle on 100 of notional, hedge its delta daily with Black-Scholes and hold it
to expiry. Option prices are not available for free over 2008-2025, so the
straddle is priced at an at-the-money implied vol mapped from the VIX, with a
mapping and a bid-ask cost both *measured on the real SPX options of Part 1*
(QuantConnect, 2012-2020).

Rule (same as the GARCH filter of Part 1, fixed in advance):
    sell only if  vega x (implied vol - forecast vol)  >  2 x option bid-ask cost
"""
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import deep_hedging as dh

# Measured on Part 1 data (QuantConnect, 2012-2020): see notes in README
ATM_IV_INTERCEPT, ATM_IV_SLOPE = 0.0095, 0.8304   # ATM straddle IV = a + b x VIX (R2 fit, 2,263 days)
HALF_SPREAD = 0.0214                              # median half bid-ask, as a share of the straddle premium
HEDGE_COST_BP = 1
EDGE_VS_COST = 2.0
WINDOW = 21
STRATEGIES = ["Always sell", "HAR", "HAR-X", "GARCH", "Boosting", "Network"]


def atm_iv(vix):
    return ATM_IV_INTERCEPT + ATM_IV_SLOPE * vix


def monthly_windows(m: pd.DataFrame, first="2012-01-01"):
    """Start dates every 21 trading days, and the price / implied-vol paths (index = 100)."""
    idx = np.flatnonzero(m.index >= pd.Timestamp(first))
    starts = [i for i in idx[::WINDOW] if i + WINDOW < len(m)]
    spy, iv = m.spy.to_numpy(), atm_iv(m.vix.to_numpy())

    def cut(x, i):
        piece = x[i:i + C.MAX_DAYS + 1]
        return np.pad(piece, (0, C.MAX_DAYS + 1 - len(piece)), mode="edge")

    paths = torch.tensor(np.stack([100 * cut(spy, i) / spy[i] for i in starts]), dtype=torch.float32)
    implied = torch.tensor(np.stack([cut(iv, i) for i in starts]), dtype=torch.float32)
    n = len(starts)
    sample = (paths, implied, torch.full((n,), 100.0), torch.full((n,), WINDOW, dtype=torch.long))
    return sample, m.index[starts]


def backtest(m: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Monthly P&L (% of notional) of every strategy; 0 in months where it stays out."""
    sample, dates = monthly_windows(m)
    with torch.no_grad():
        hedge = dh.hedge_positions(*sample, "Black-Scholes")
        pnl, _ = dh.seller_pnl(*sample, hedge, HEDGE_COST_BP)
    paths, implied, strike, days = sample
    tau = days.float() * C.DT
    s0, vol0 = paths[:, 0], implied[:, 0]
    premium = dh.bs_price(s0, strike, tau, vol0)
    d1 = dh.bs_d1(s0, strike, tau, vol0)
    vega = 2 * s0 * torch.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) * tau.sqrt()
    cost = HALF_SPREAD * premium
    net = (pnl - cost).numpy()

    out = pd.DataFrame(index=dates)
    out["implied_vol"] = vol0.numpy()
    out["premium"] = premium.numpy()
    out["Always sell"] = net
    for model in STRATEGIES[1:]:
        fc_vol = np.sqrt(forecasts[model].reindex(dates).to_numpy())
        edge = vega.numpy() * (vol0.numpy() - fc_vol)
        sell = edge > EDGE_VS_COST * cost.numpy()
        out[f"{model} forecast vol"] = fc_vol
        out[model] = np.where(sell, net, 0.0)
    return out


def summary(bt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, (a, b) in (("2012-2020 (development)", (2012, 2020)), ("2021-2025 (holdout)", (2021, 2025))):
        part = bt[(bt.index.year >= a) & (bt.index.year <= b)]
        for s in STRATEGIES:
            x = part[s].to_numpy()
            traded = x != 0
            rows.append({"period": label, "strategy": s, "months": len(x), "months sold": int(traded.sum()),
                         "total P&L (% notional)": x.sum(), "return/risk (ann.)": x.mean() / x.std() * np.sqrt(12),
                         "worst month": x.min(), "winning months sold (%)":
                         100 * (x[traded] > 0).mean() if traded.any() else np.nan})
    return pd.DataFrame(rows)


def verdict(summ: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered: a filter is kept only if it beats 'Always sell' on return/risk in BOTH
    periods, without a worse worst month."""
    rows = []
    for s in STRATEGIES[1:]:
        ok = True
        for period, part in summ.groupby("period"):
            base = part[part.strategy == "Always sell"].iloc[0]
            row = part[part.strategy == s].iloc[0]
            ok &= row["return/risk (ann.)"] > base["return/risk (ann.)"] and row["worst month"] >= base["worst month"]
        rows.append({"filter": s, "kept": bool(ok)})
    return pd.DataFrame(rows)
