# Project context for Claude Code

## Who I am
Benjamin, MSc Quantitative Finance student (VU Amsterdam, Duisenberg programme), targeting
prop trading / options market making (Optiver, IMC, Flow Traders). This repo is a portfolio
project for those interviews.

## Language rules
- Code, comments, README and charts: **English** (recruiters will read it).
- Explanations to me in the chat: **French**, intuition first, formulas only as support.

## The project: "Who earns the volatility risk premium?"
1. **Part 1 — price taker (done on QuantConnect).** Delta-hedged short ATM SPX straddles,
   2012-2020, custom Black-Scholes engine, daily Greeks P&L attribution
   (theta / gamma / vega / delta / residual).
2. **Part 2 — deep hedging (done in the QuantConnect research notebook).** A small neural
   network learns the hedge under transaction costs, trained only on simulated Heston paths,
   tested once on real SPY + VIX data 2012-2020.
3. **Part 3 — market maker simulator (not started).** Quote bid/ask around a model price,
   inventory skew (Avellaneda-Stoikov), informed vs uninformed clients (adverse selection).

## Results so far (QuantConnect, 2012-2020, $1M, notional = 1x index)
| Version | Ann. return | Sharpe (QC) | Max DD | Notes |
|---|---|---|---|---|
| V0 sell monthly, exit 7 days before expiry | 1.08% | -0.14 | 10.6% | gross P&L ~+265k: theta +1.74M, gamma -1.41M, vega -158k |
| V1 sell only if GARCH(1,1) forecast < implied by 2x spread | 0.53% | -0.29 | 12.2% | rejected: adverse selection (sold right before Aug 2015 / Feb 2018) |
| V2 hold to settlement (cash-settled at Friday open) | 1.14% | -0.13 | 13.9% | option spread cost halved, gamma of the last week took it back |

- Implied vol exceeded realized by ~11% (theta/gamma ratio 1.24 -> sqrt 1.11).
- Option bid-ask costs ate ~59% of the gross premium in V0 (~157k); SPY hedge costs only ~8-17k.
- Sharpe recomputed with Fama-French daily RF: ~0.15 for V0 and V2.
- Known data issue fixed: one bad option trade print on 2012-02-22 made equity negative;
  fix = data filter that only uses bid/ask quotes (limits relative to strike, not to P&L).
- Known engine issue in V2: QC simulated early assignment of 7 European SPX options the night
  before settlement. Should be disabled before final numbers.

### Deep hedging (research notebook, real SPY windows, VIX as vol input)
Non-overlapping monthly windows, P&L in % of notional, **excludes option bid-ask costs**:
| Hedge cost | Method | Total | Worst month | Return/risk (ann.) |
|---|---|---|---|---|
| 1 bp | Black-Scholes | +78% | -6.2% | 1.91 |
| 1 bp | Network | +64% | -5.7% | 1.76 |
| 50 bp | Black-Scholes | -90% | -7.8% | -1.98 |
| 50 bp | Network | -17% | -5.3% | -0.41 |
- At 1 bp the network cuts CVaR95 by ~22% but earns ~19% less: it hedges ~0.10 delta *less*
  than Black-Scholes (spot/vol correlation learned from Heston, rho = -0.7), i.e. a small
  short-market bias that cost money in the 2012-2020 bull market.
- At high costs it rebalances only part of the way to the target delta (no-trade behaviour).

### Earlier side projects (keep out of the main story)
- EWA/EWC pairs trading: too few trades to conclude; cointegration filter made it worse.
- 12-1 momentum long/short on top-500 US stocks: Sharpe 0.12; corr 0.89 with French's MOM
  factor; FF5+MOM alpha not significant. Vol targeting: Sharpe 0.17, DD 33% -> 25%, failed
  the pre-set criteria (Sharpe > 0.3 and DD < 20%).

### Volatility Lab results (first and only holdout run, 23 Dec 2026)
- Forecasting: network best holdout QLIKE (0.214 vs HAR-X 0.229) but DM p = 0.21 -> not better.
  Boosting worst everywhere.
- Strategy: HAR and GARCH filters pass the pre-registered rule; HAR-X, boosting, network fail.
- Deep hedging: network vs Whalley-Wilmott, CVaR CIs include 0 at 1/10/50 bp -> not justified.
- The 2021-2025 holdout is now used: do not tune anything on it.

## Research rules (non-negotiable)
- Fix parameters and success criteria **before** running. One try per idea; failures are
  reported, not tuned away.
- Never add a rule because of something seen in 2012-2020 results (e.g. "avoid March 2020").
- 2021-2025 is an untouched holdout.
- Always compare against the simple baseline (Black-Scholes delta, 5-delta band).

## Files
- `app.py` (Streamlit dashboard, 5 tabs) and `run.py` (computes results if missing, opens the dashboard)
- `volpremium/`: pricing, options (Black-76), surface (SVI + arbitrage checks), simulation (Heston),
  deep_hedging (+ min-variance delta, Whalley-Wilmott), robustness (seeds, bootstrap),
  forecasting (HAR, HAR-X, GARCH, boosting, network, walk-forward, QLIKE, Diebold-Mariano),
  strategy (forecast-filtered short straddles), data / market (Yahoo Finance, cached in data/).
- `scripts/run_research.py` -> every result in `results/`
- `tests/`: pytest, `tests/synthetic.py` makes a fake market for offline tests
- `quantconnect/`: the exact code that ran on QuantConnect (reference, do not break).
  QC free tier limits: 32,000 characters per file, 1.5 min to initialize, no Object Store writes.
- Measured on Part 1 data: ATM straddle IV = 0.0095 + 0.8304 x VIX; half bid-ask = 2.14 % of premium.
