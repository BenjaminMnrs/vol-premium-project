"""Daily market data for the forecasting and strategy research (2008-2025)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "market_daily.csv"
START, END = "2008-01-01", "2026-01-01"
TICKERS = {"SPY": "spy", "^VIX": "vix", "^VIX3M": "vix3m"}


def load_market() -> pd.DataFrame:
    """Columns: spy (adjusted close), vix and vix3m (in vol units, 0.20 = 20 %), ret (log return)."""
    if not CACHE.exists():
        import yfinance as yf

        raw = yf.download(list(TICKERS), start=START, end=END, auto_adjust=True, progress=False)["Close"]
        df = raw.rename(columns=TICKERS)[list(TICKERS.values())].dropna()
        df[["vix", "vix3m"]] = df[["vix", "vix3m"]] / 100
        CACHE.parent.mkdir(exist_ok=True)
        df.to_csv(CACHE)
    df = pd.read_csv(CACHE, index_col=0, parse_dates=True).dropna()
    df["ret"] = np.log(df.spy).diff()
    return df.dropna()
