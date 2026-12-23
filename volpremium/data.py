"""Real market data: daily SPY closes and VIX, cached in data/."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C

CACHE = Path(__file__).resolve().parent.parent / "data" / "spy_vix_daily.csv"


def load_spy_vix(start=C.REAL_START, end=C.REAL_END) -> pd.DataFrame:
    """Columns: spy (adjusted close), vol (VIX / 100). Downloads once with yfinance."""
    if not CACHE.exists():
        import yfinance as yf

        raw = yf.download(["SPY", "^VIX"], start=start, end=end,
                          auto_adjust=True, progress=False)["Close"]
        df = pd.DataFrame({"spy": raw["SPY"], "vol": raw["^VIX"] / 100}).dropna()
        CACHE.parent.mkdir(exist_ok=True)
        df.to_csv(CACHE)
    df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    return df.loc[start:end].dropna()


def windows(market: pd.DataFrame, step: int, window=C.WINDOW):
    """One-month hedging windows starting every `step` days, price rescaled to 100.

    Returns the same tuple as simulate_heston, plus the start dates.
    """
    spy, vol = market.spy.to_numpy(), market.vol.to_numpy()
    starts = list(range(0, len(market) - window, step))

    def cut(x, i):
        piece = x[i:i + C.MAX_DAYS + 1]
        return np.pad(piece, (0, C.MAX_DAYS + 1 - len(piece)), mode="edge")

    paths = np.stack([100 * cut(spy, i) / spy[i] for i in starts])
    implied = np.stack([cut(vol, i) for i in starts])
    n = len(starts)
    sample = (torch.tensor(paths, dtype=torch.float32), torch.tensor(implied, dtype=torch.float32),
              torch.full((n,), 100.0), torch.full((n,), window, dtype=torch.long))
    return sample, market.index[starts]
