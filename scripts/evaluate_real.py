"""One-off test on real SPY prices with VIX as the volatility input, 2012-2020.

Requires the trained networks (scripts/train.py) and an internet connection the
first time (yfinance download, then cached in data/).

    python scripts/evaluate_real.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from volpremium import config as C  # noqa: E402
from volpremium import deep_hedging as dh  # noqa: E402
from volpremium.data import load_spy_vix, windows  # noqa: E402


def main():
    nets = {c: dh.load(ROOT / "models" / f"hedge_net_{c}bp.pt") for c in C.COSTS_BP}
    market = load_spy_vix()

    # Overlapping windows (every 5 days): more scenarios for the risk measures
    overlapping, _ = windows(market, step=5)
    table = dh.evaluate_table(overlapping, nets)
    table.to_csv(ROOT / "results" / "real_spy_overlapping.csv", index=False)
    print(f"Real SPY, {len(overlapping[0])} overlapping one-month windows\n")
    print(table.round(3).to_string(index=False))

    # Non-overlapping months: cumulative P&L, like an equity curve
    months, dates = windows(market, step=C.WINDOW)
    fig, axes = plt.subplots(1, len(C.COSTS_BP), figsize=(15, 4))
    summary = []
    for ax, c in zip(axes, C.COSTS_BP):
        _, pnls = dh.evaluate(months, nets[c], c)
        for m in dh.METHODS:
            x = pnls[m]
            ax.plot(dates, np.cumsum(x), label=m)
            summary.append({"cost_bp": c, "method": m, "total_pct_notional": x.sum(),
                            "worst_month": x.min(),
                            "return_risk_annual": x.mean() / x.std() * np.sqrt(12)})
        ax.set_title(f"Hedging cost: {c} bp")
        ax.set_ylabel("Cumulative P&L (% of notional)")
        ax.legend()
    fig.suptitle("Short one-month SPY straddle, priced at VIX, option bid-ask excluded")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "real_spy_cumulative_pnl.png", dpi=120)
    summary = pd.DataFrame(summary)
    summary.to_csv(ROOT / "results" / "real_spy_monthly.csv", index=False)
    print("\nNon-overlapping months\n")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
