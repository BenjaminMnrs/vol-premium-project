"""Run the whole research pipeline and store every result in results/.

    python scripts/run_research.py            # everything (about 10-20 minutes on a laptop)
    python scripts/run_research.py --fast     # skip the 12 extra network trainings

1. Volatility forecasting: HAR, HAR-X, GARCH, boosting, network, walk-forward 2011-2025
2. Strategy: monthly short straddles, always vs filtered by each forecast
3. Deep hedging robustness: analytic rivals, 5 seeds, bootstrap CIs, 2021-2025 holdout
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from volpremium import config as C  # noqa: E402
from volpremium import deep_hedging as dh  # noqa: E402
from volpremium import forecasting as F  # noqa: E402
from volpremium import robustness as R  # noqa: E402
from volpremium import strategy as S  # noqa: E402
from volpremium.data import windows  # noqa: E402
from volpremium.market import load_market  # noqa: E402
from volpremium.simulation import simulate_heston  # noqa: E402

RESULTS = ROOT / "results"
SEED_DIR = ROOT / "models" / "seeds"
START = time.time()


def say(msg):
    print(f"[{time.time() - START:5.0f} s] {msg}", flush=True)


def forecasting(market):
    say("1/3 Volatility forecasting (walk-forward, one refit per year)")
    df = F.build_dataset(market)
    fc = F.walk_forward(df, market.ret, log=say)
    fc.to_csv(RESULTS / "forecasts.csv")
    card = F.scorecard(fc)
    card.to_csv(RESULTS / "forecast_scorecard.csv", index=False)
    print(card.round(3).to_string(index=False))
    return fc


def strategy(market, fc):
    say("2/3 Strategy backtest")
    bt = S.backtest(market, fc)
    bt.to_csv(RESULTS / "strategy_monthly.csv")
    summ = S.summary(bt)
    summ.to_csv(RESULTS / "strategy_summary.csv", index=False)
    verdict = S.verdict(summ)
    verdict.to_csv(RESULTS / "strategy_verdict.csv", index=False)
    print(summ.round(2).to_string(index=False))
    print(verdict.to_string(index=False))


def robustness(market, fast):
    say("3/3 Deep hedging robustness")
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    nets = {}
    for c in C.COSTS_BP:
        nets[c] = [dh.load(ROOT / "models" / f"hedge_net_{c}bp.pt")]
        for s in ([] if fast else R.SEEDS[1:]):
            path = SEED_DIR / f"hedge_net_{c}bp_seed{s}.pt"
            if not path.exists():
                say(f"  training network {c} bp, seed {s}")
                dh.save(R.train_seed(c, s), path)
            nets[c].append(dh.load(path))

    gammas = {}
    for c in C.COSTS_BP:
        gammas[c], _ = R.tune_whalley_wilmott(c)
    (RESULTS / "robust_ww_gamma.json").write_text(json.dumps({str(k): v for k, v in gammas.items()}))

    torch.manual_seed(C.TEST_SEED)
    sim = simulate_heston(C.N_TEST)
    real = market.rename(columns={"vix": "vol"})[["spy", "vol"]]
    rows, monthly, verdict = [], [], []
    for c in C.COSTS_BP:
        sim_pnl = R.pnl_by_method(sim, nets[c], c, gammas[c])
        for m in sim_pnl:
            rows.append({"data": "simulated Heston", "cost_bp": c, "method": m, **stats(sim_pnl[m])})
        best = min(dh.ANALYTIC, key=lambda m: dh.cvar(sim_pnl[m]))          # picked on simulation
        for period, (a, b) in R.PERIODS.items():
            part = real.loc[a:b]
            sample, dates = windows(part, step=C.WINDOW)
            pnl = R.pnl_by_method(sample, nets[c], c, gammas[c])
            pnl.index = pd.Index(dates, name="date")
            for m in pnl:
                rows.append({"data": f"real SPY {period}", "cost_bp": c, "method": m, **stats(pnl[m])})
            long = pnl.reset_index().melt(id_vars="date", var_name="method", value_name="pnl")
            long["cost_bp"], long["period"] = c, period
            monthly.append(long)
            net = pnl["Network (mean of seeds)"].to_numpy()
            rival = pnl[best].to_numpy()
            est, lo, hi = R.block_bootstrap_diff(net, rival, dh.cvar)
            mean_est, mean_lo, mean_hi = R.block_bootstrap_diff(net, rival, np.mean)
            verdict.append({"cost_bp": c, "period": period, "best analytic (on simulation)": best,
                            "CVaR net - rival": est, "CI low": lo, "CI high": hi,
                            "mean P&L net - rival": mean_est, "mean CI low": mean_lo, "mean CI high": mean_hi,
                            "network justified": bool(hi < 0) if period == "2021-2025" else None})
    pd.DataFrame(rows).to_csv(RESULTS / "robust_metrics.csv", index=False)
    pd.concat(monthly).to_csv(RESULTS / "robust_monthly.csv", index=False)
    verdict = pd.DataFrame(verdict)
    verdict.to_csv(RESULTS / "robust_verdict.csv", index=False)
    print(verdict.round(3).to_string(index=False))


def stats(x):
    x = np.asarray(x)
    return {"mean": x.mean(), "std": x.std(), "cvar95": dh.cvar(x), "worst": x.min(), "n": len(x)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="one network per cost instead of five")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    market = load_market()
    say(f"market data: {market.index[0].date()} to {market.index[-1].date()}, {len(market)} days")
    fc = forecasting(market)
    strategy(market, fc)
    robustness(market, args.fast)
    say("done: run `python run.py` to open the dashboard")


if __name__ == "__main__":
    main()
