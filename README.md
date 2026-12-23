# Volatility Lab — who earns the S&P 500 volatility risk premium?

A research project on the S&P 500 volatility risk premium, from the point of view of
someone who **takes** prices on the screen, with an interactive dashboard
(`python run.py`).

1. **Short straddles on SPX (QuantConnect backtest, 2012-2020).** Is the premium there,
   and how much of it survives trading costs?
2. **Deep hedging.** Can a neural network trained on simulated markets hedge the
   position better than Black-Scholes, and better than the best analytic formulas?
3. **Forecasting volatility with machine learning.** Do boosting or a neural network
   beat HAR-X (HAR + VIX) out of sample?
4. **Forecast-filtered vol selling.** Does a better forecast turn vol selling into a
   better strategy, or does adverse selection win again?
5. **Live implied volatility surface.** Today's SPY option chain, fitted with SVI and
   checked for static arbitrage.

Every parameter and every success criterion was fixed before the corresponding run.
Ideas that failed are reported, not tuned away. 2021-2025 is kept as an untouched holdout.

---

## Part 1 — Delta-hedged short straddles on SPX

Each month, sell an at-the-money SPX straddle (notional = 1x capital), hedge the delta
daily with SPY using a hand-written Black-Scholes engine, and explain the daily P&L
with the Greeks.

The seller's daily P&L follows from Ito's lemma:

$$\text{PnL} \approx \tfrac12\,\Gamma S^2\left(\sigma_{\text{impl}}^2\,dt - \left(\tfrac{dS}{S}\right)^2\right) - \text{vega}\,d\sigma_{\text{impl}}$$

The seller collects a "rent" (theta) and pays for every move squared (gamma).

| Version (2012-2020, USD 1M) | Ann. return | Sharpe | Max drawdown |
|---|---|---|---|
| V0: sell monthly, exit 7 days before expiry | 1.08% | -0.14 | 10.6% |
| V1: sell only if a GARCH(1,1) forecast is below implied by 2x the spread | 0.53% | -0.29 | 12.2% |
| V2: hold to cash settlement | 1.14% | -0.13 | 13.9% |

Sharpe as reported by QuantConnect; with the Fama-French daily risk-free rate it is about 0.15 for V0 and V2.

**P&L attribution of V0:** theta +1.74M USD, gamma -1.41M USD, vega -0.16M USD, delta ≈ 0.
Gross P&L ≈ +265k USD, of which **≈ 59% was paid away in option bid-ask spreads**.

**Findings**
- The premium is real: implied variance exceeded realised variance by about 24%
  (≈ 11% in volatility terms).
- The delta hedge works: the delta bucket ends near zero.
- The GARCH filter made things worse. Options that look expensive against a backward-looking
  forecast are often expensive for a reason (V1 sold just before August 2015 and February 2018):
  **adverse selection**.
- Holding to expiry halved the option costs, but the gamma of the last week took it back.
- Conclusion: the premium mostly goes to whoever *quotes* the spread, not to whoever crosses it.

**Data and engine issues found along the way**
- A single bad option trade print (2012-02-22) pushed equity below zero and stopped the
  backtest. Fix: value options from bid/ask quotes only, with limits set relative to the
  strike, never relative to P&L.
- A first version removed option contracts before their closing orders had filled, leaving
  unhedged options to expiry. Fixed by waiting for fills.
- In V2 the engine simulated early assignment of a few European SPX options the night before
  settlement. Known limitation, to be disabled before final numbers.

Code: [`quantconnect/`](quantconnect/) (exactly what ran on QuantConnect).

---

## Part 2 — Deep hedging

Black-Scholes assumes continuous, free hedging. With transaction costs that is no longer
optimal: it can pay to rebalance less. A small network (5 inputs, 2 x 32 hidden units)
chooses the hedge every day from

`(log(S/K) / (σ√τ), τ / τ_max, current hedge, Black-Scholes delta, implied vol)`

and is trained to minimise the **CVaR 95** (mean loss of the worst 5% of months) of

$$\text{PnL} = \text{premium} - |S_T - K| + \sum_k \delta_k (S_{k+1}-S_k) - c\sum_k |\delta_k - \delta_{k-1}|\,S_k$$

following Buehler, Gonon, Teichmann & Wood (2019), *Deep hedging*.

- **Training:** only simulated Heston markets (κ = 3, θ = 0.04, ξ = 0.7, ρ = -0.7, starting vol
  8%-60%, maturities 14-40 trading days), fresh scenarios at every step, so nothing can be memorised.
- **Baselines:** Black-Scholes delta every day, and the 5-delta band used in Part 1.
- **Test:** once, on real SPY 2012-2020 with the VIX as the volatility input.

### Results on real SPY prices (non-overlapping months, option bid-ask excluded)

| Hedge cost | Method | Total P&L (% notional) | Worst month | Return / risk (ann.) |
|---|---|---|---|---|
| 1 bp | Black-Scholes | +80% | -6.2% | 1.94 |
| 1 bp | 5-delta band | +79% | -6.6% | 1.91 |
| 1 bp | Network | +65% | -5.7% | 1.78 |
| 10 bp | Black-Scholes | +49% | -6.5% | 1.17 |
| 10 bp | 5-delta band | +50% | -6.8% | 1.19 |
| 10 bp | Network | +38% | -5.5% | 1.03 |
| 50 bp | Black-Scholes | -88% | -7.8% | -1.95 |
| 50 bp | 5-delta band | -81% | -8.1% | -1.80 |
| 50 bp | Network | -16% | -5.3% | -0.40 |

Output of `scripts/evaluate_real.py` (SPY and VIX from Yahoo Finance, 449 overlapping and 107
non-overlapping windows). A first run in the QuantConnect research environment, on its own SPY
and VIX data, gave the same picture to within about 1 point.

**Findings**
- The network generalises from simulation to real data: its behaviour on 2012-2020 SPY
  matches what it does on unseen Heston paths.
- When hedging is expensive (50 bp) it halves trading costs and sharply reduces the worst months.
- At SPY-like costs (1 bp) it acts as **insurance**: CVaR 95 is about 22% lower, but the average
  P&L is about 19% lower, so return/risk is slightly worse.
- Why: it hedges about 0.10 delta *less* than Black-Scholes. In Heston, as in the S&P 500, volatility
  falls when the index rises, which helps a straddle seller, and the network accounts for it.
  This is the minimum-variance delta effect (Hull & White, 2017). The price is a small short-market
  bias, which cost money in the 2012-2020 bull market.
- None of this touches the option bid-ask spread, the main cost found in Part 1.

`results/hedge_surface_3d.html` shows the learned hedge next to the Black-Scholes delta in 3D.

### Is a neural network needed? Analytic rivals, seeds and confidence intervals

The network learns two things that have closed-form counterparts, so it must beat them:

- **Min-variance delta**: Black-Scholes delta + vega × the expected move of implied vol per
  unit move of the index. In Heston, regressing d(implied vol) on dS gives
  $f(\tau)\,\rho\,\xi / (2\sigma_{impl} S)$, with $f(\tau) = (1-e^{-\kappa\tau})/(\kappa\tau)$.
- **Whalley-Wilmott (1997) band** around the min-variance delta: do nothing while the hedge stays
  within $\pm(3\lambda S\Gamma^2 / 2\gamma)^{1/3}$, else move to the edge of the band. The risk
  aversion $\gamma$ is tuned on simulated markets only, like the network.

Five networks per cost (different seeds), paired 6-month block bootstrap (2,000 resamples),
2012-2020 and a 2021-2025 holdout. **Pre-registered criterion:** the network is justified at a
given cost only if its CVaR 95 on 2021-2025 is below that of the best analytic hedge (chosen on
simulation), with the 95 % interval of the difference entirely below zero.

First check, on 20,000 simulated paths: at 1 bp the network beats Whalley-Wilmott (CVaR 3.88 vs 4.02), but
**at 50 bp Whalley-Wilmott beats the network (6.06 vs 6.34)**: when hedging is expensive, a
40-year-old formula does better than the neural network. On real SPY data, network (mean of 5 seeds) minus Whalley-Wilmott, 95 % block-bootstrap intervals:

| Cost | Period | CVaR 95 difference | Mean P&L difference | Network justified? |
|---|---|---|---|---|
| 1 bp | 2012-2020 | +0.01 [-0.64, +0.72] | +0.08 [+0.03, +0.12] | |
| 1 bp | 2021-2025 | -0.18 [-0.38, +0.12] | +0.05 [-0.04, +0.12] | **no** |
| 10 bp | 2012-2020 | -0.03 [-0.66, +0.69] | +0.06 [+0.00, +0.11] | |
| 10 bp | 2021-2025 | -0.11 [-0.43, +0.21] | -0.01 [-0.12, +0.07] | **no** |
| 50 bp | 2012-2020 | -0.62 [-2.38, +0.43] | +0.28 [+0.16, +0.44] | |
| 50 bp | 2021-2025 | +0.07 [-0.31, +0.52] | +0.14 [+0.02, +0.22] | **no** |

**Verdict: by the pre-registered criterion, the network is not justified at any cost.** On real
data its tail risk cannot be told apart from a 1997 closed-form rule. It does earn a slightly
higher average P&L in most cases, but that was not the objective it was trained for, and with
about 60 holdout months the CVaR intervals are wide. A closed-form hedge built on the right idea
(min-variance delta + a no-trade band) captures most of what the network learned.

---

## Part 3 — Forecasting next-month realised volatility

Target: log of the annualised realised variance over the next 21 trading days.
Features known at the close: realised variance over 1, 5, 21 and 63 days, downside variance,
VIX², VIX / VIX3M (term structure), past 5- and 21-day returns.

| Model | Idea |
|---|---|
| HAR | Corsi (2009): daily, weekly, monthly realised variance |
| HAR-X | HAR + VIX²: the strong linear benchmark |
| GARCH(1,1) | average forecast variance over 21 days |
| Boosting | gradient-boosted trees, all features |
| Network | 2 x 32 units, all features, early stopping, average of 5 seeds |

Walk-forward 2011-2025: each model is refitted once a year on past data only, with the 21 days
before the test year purged so that no training target overlaps the test. Loss: QLIKE (Patton, 2011).
**Pre-registered rule:** an ML model counts as better only if it beats HAR-X on the 2021-2025
holdout with a one-sided Diebold-Mariano p-value below 5 % (Newey-West, 21 lags).

| QLIKE (lower is better) | HAR | HAR-X | GARCH | Boosting | Network | VIX² alone |
|---|---|---|---|---|---|---|
| 2012-2020 | 0.506 | 0.481 | 0.483 | 0.628 | 0.501 | 0.451 |
| 2021-2025 (holdout) | 0.248 | 0.229 | 0.240 | 0.278 | **0.214** | 0.276 |

**Verdict: no ML model passes.** The network has the lowest holdout loss, but the Diebold-Mariano
test against HAR-X gives p = 0.21, far from 5 %, and it was worse than HAR-X on 2012-2020.
Gradient boosting is the worst model in both periods: with a signal this noisy, trees fit the noise.

## Part 4 — Does a better forecast make vol selling pay?

Every 21 trading days, sell a one-month at-the-money SPY straddle on 100 of notional, hedge it
daily, hold it to expiry. Free option prices do not exist over 2008-2025, so the straddle is
priced at an at-the-money vol mapped from the VIX. **The mapping and the bid-ask cost were measured
on the real SPX options of Part 1**: ATM straddle vol ≈ 0.95 % + 0.83 × VIX (2,263 days),
half bid-ask ≈ 2.1 % of the premium (median of 108 sales).

Same rule as the GARCH filter that failed in Part 1, fixed in advance: sell only if
vega × (implied vol − forecast vol) > 2 × bid-ask cost. A filter is kept only if it beats
"always sell" on return/risk in **both** 2012-2020 and 2021-2025, with no worse worst month.

| Filter | Months sold (dev / holdout) | Return/risk, ann. (dev / holdout) | Worst month (dev / holdout) | Kept? |
|---|---|---|---|---|
| Always sell | 108 / 59 | 0.67 / 0.70 | -7.6 % / -5.7 % | baseline |
| **HAR** | 35 / 16 | **0.93 / 1.50** | **-1.9 % / -0.8 %** | **yes** |
| GARCH | 21 / 22 | 0.74 / 0.72 | -1.9 % / -1.6 % | yes, narrowly |
| HAR-X | 66 / 22 | 0.38 / 0.42 | -4.6 % / -1.7 % | no |
| Boosting | 61 / 44 | 0.65 / 1.01 | -4.6 % / -1.8 % | no |
| Network | 34 / 32 | 0.48 / 1.08 | -4.6 % / -1.8 % | no |

**Verdict: the two simplest filters pass; the more accurate forecasts fail.** A better
volatility forecast is not a better trading signal. A plausible reading: HAR only looks at past
realised volatility, so it sells when implied vol jumps above recent realised vol; models that
include the VIX tend to agree with the market and see less edge. Caveats: HAR sold only 16 times
in the holdout, straddles are priced from the VIX rather than real quotes, and this contradicts the
GARCH filter that failed on real options in Part 1 (different exit rule and period).

## Part 5 — Live implied volatility surface

`app.py`, first tab. For each listed expiry: the forward is inferred from put-call parity near
the money, implied vols are computed from out-of-the-money options with a vectorised Black-76
inversion, raw SVI (Gatheral, 2004) is fitted to total variance, and the fitted surface is checked
for butterfly arbitrage (Durrleman's condition) and calendar arbitrage.

---

## Limits

- One market (SPX/SPY), daily hedging only.
- Parts 3-4 price the straddle from the VIX, not from real option quotes; skew and term-structure
  effects beyond the measured mapping are ignored.
- The backtest approximates settlement with the index 5 minutes after the open.
- Implied vol in the deep-hedging test is the VIX (30-day, model-free), not the straddle's own vol.
- Real-data windows overlap in the risk table; one training seed only.
- Part 1 code and the deep-hedging research were written with the help of an AI assistant;
  every design choice and result above is mine to explain.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest          # 29 tests: pricing, SVI, forecasting, strategy, hedging
python run.py             # first run computes everything (10-20 min), then opens the dashboard
```

Individual steps: `scripts/train.py`, `scripts/evaluate_real.py`, `scripts/run_research.py`,
`scripts/plot_surface_3d.py`.

## Next

A market-making simulator. Quote around a model price, skew quotes with inventory
(Avellaneda-Stoikov), and face both uninformed and informed clients, to measure what spread is
needed to survive adverse selection.
