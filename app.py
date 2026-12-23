"""Volatility Lab: interactive dashboard for the whole project.

    python run.py                 # or: streamlit run app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from volpremium import config as C  # noqa: E402
from volpremium import deep_hedging as dh  # noqa: E402
from volpremium.surface import demo_chain, fetch_chain, fit_errors, surface_grid, svi_total_variance  # noqa: E402

RESULTS = ROOT / "results"
st.set_page_config(page_title="Volatility Lab", layout="wide")
_new = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 46)
WIDE = {"width": "stretch"} if _new else {"use_container_width": True}
import inspect as _inspect
_plot_params = _inspect.signature(st.plotly_chart).parameters
PLOT = {"width": "stretch"} if "width" in _plot_params else {"use_container_width": True}


def load_csv(name, **kw):
    path = RESULTS / name
    return pd.read_csv(path, **kw) if path.exists() else None


def missing(name):
    st.info(f"`results/{name}` not found. Run `python scripts/run_research.py` first.")


# ------------------------------------------------------------------ live surface
@st.cache_data(ttl=600, show_spinner="Downloading the option chain from Yahoo Finance...")
def live_chain(ticker, max_expiries):
    return fetch_chain(ticker, max_expiries=max_expiries)


def surface_tab():
    st.subheader("Implied volatility surface, fitted with raw SVI")
    c1, c2, c3 = st.columns([1, 1, 2])
    ticker = c1.text_input("Underlying", "SPY")
    max_exp = c2.slider("Expiries", 4, 16, 10)
    demo = c3.toggle("Demo data (synthetic, offline)", value=False)
    try:
        slices, spot, rate = demo_chain() if demo else live_chain(ticker, max_exp)
    except Exception as exc:  # network down, Yahoo blocking the server...
        st.info(f"Live quotes from Yahoo Finance are unavailable right now ({type(exc).__name__}); "
                "showing the synthetic demo surface instead.")
        slices, spot, rate = demo_chain()
        demo = True
    if len(slices) < 2:
        st.warning("Not enough usable expiries to build a surface.")
        return
    if demo:
        st.warning("DEMO: synthetic quotes generated from an SVI model, not market data.")

    k, years, iv, butterfly, calendar = surface_grid(slices)
    days = years * 365
    st.caption(f"Spot {spot:.2f} | rate {rate:.2%} | {len(slices)} expiries | "
               f"{sum(len(s.points) for s in slices)} quotes used | "
               f"butterfly violations on grid: {int(butterfly.sum())} | calendar violations: {int(calendar.sum())}")

    fig = go.Figure()
    fig.add_trace(go.Surface(x=100 * (np.exp(k) - 1), y=days, z=100 * iv, colorscale="Viridis", opacity=0.9,
                             colorbar=dict(title="IV %"), name="SVI fit"))
    pts = pd.concat([s.points.assign(days=s.years * 365) for s in slices])
    fig.add_trace(go.Scatter3d(x=100 * (np.exp(pts.k) - 1), y=pts.days, z=100 * pts.iv, mode="markers",
                               marker=dict(size=2, color="white"), name="market quotes"))
    fig.update_layout(height=650, scene=dict(xaxis_title="Strike vs forward (%)", yaxis_title="Days to expiry",
                                             zaxis_title="Implied vol (%)"), margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, **PLOT)

    left, right = st.columns(2)
    smile = go.Figure()
    for s in slices:
        kk = np.linspace(s.points.k.min(), s.points.k.max(), 100)
        line = smile.add_trace(go.Scatter(x=100 * (np.exp(kk) - 1),
                                          y=100 * np.sqrt(svi_total_variance(kk, *s.params) / s.years),
                                          mode="lines", name=f"{s.expiry.date()} ({s.years * 365:.0f} d)"))
        smile.add_trace(go.Scatter(x=100 * (np.exp(s.points.k) - 1), y=100 * s.points.iv, mode="markers",
                                   marker=dict(size=4), showlegend=False, hoverinfo="skip"))
    smile.update_layout(title="Smiles: market (dots) vs SVI (lines)", xaxis_title="Strike vs forward (%)",
                        yaxis_title="Implied vol (%)", height=450)
    left.plotly_chart(smile, **PLOT)
    errors = fit_errors(slices)
    term = go.Figure(go.Scatter(x=errors.days, y=100 * errors.atm_iv, mode="lines+markers"))
    term.update_layout(title="At-the-money term structure", xaxis_title="Days to expiry",
                       yaxis_title="ATM implied vol (%)", height=450)
    right.plotly_chart(term, **PLOT)
    st.dataframe(errors.round(3), **WIDE)
    st.markdown(
        "**How it works.** For each expiry the forward is inferred from put-call parity near the money, "
        "implied vols come from out-of-the-money options only, and raw SVI "
        "$w(k) = a + b(\\rho(k-m) + \\sqrt{(k-m)^2 + \\sigma^2})$ is fitted to total variance "
        "$w = \\sigma_{impl}^2 T$. Butterfly arbitrage is checked with Durrleman's condition $g(k) \\geq 0$, "
        "calendar arbitrage by requiring $w$ to increase with maturity.")


# ------------------------------------------------------------------ forecasting
def forecasting_tab():
    st.subheader("Forecasting next-month realised volatility")
    card, fc = load_csv("forecast_scorecard.csv"), load_csv("forecasts.csv", index_col=0, parse_dates=True)
    if card is None or fc is None:
        return missing("forecast_scorecard.csv")
    st.markdown("Walk-forward: every model is refitted once a year on past data only, with a 21-day purge. "
                "Loss: QLIKE (lower is better). Benchmark: **HAR-X** (HAR + VIX²). "
                "Pre-registered rule: an ML model counts as better only if it beats HAR-X on the **2021-2025 "
                "holdout** with a Diebold-Mariano one-sided p-value below 5 %.")
    st.dataframe(card.round(3), **WIDE)
    hold = card[card.period.str.contains("holdout")]
    for m in ("Boosting", "Network"):
        row = hold[hold.model == m]
        if len(row):
            p = float(row["p (beats HAR-X)"].iloc[0])
            st.write(f"- **{m}**: {'beats' if p < 0.05 else 'does not beat'} HAR-X on the holdout (p = {p:.3f})")
    models = st.multiselect("Models to plot", ["HAR", "HAR-X", "GARCH", "Boosting", "Network", "implied"],
                            default=["HAR-X", "Network", "implied"])
    fig = go.Figure(go.Scatter(x=fc.index, y=100 * np.sqrt(fc.realised), name="realised (next 21 days)",
                               line=dict(color="black", width=1)))
    for m in models:
        fig.add_trace(go.Scatter(x=fc.index, y=100 * np.sqrt(fc[m]), name="VIX" if m == "implied" else m,
                                 line=dict(width=1)))
    fig.add_vrect(x0="2021-01-01", x1=str(fc.index[-1].date()), fillcolor="orange", opacity=0.08,
                  annotation_text="holdout", line_width=0)
    fig.update_layout(yaxis_title="Annualised volatility (%)", yaxis_type="log", height=500)
    st.plotly_chart(fig, **PLOT)


# ------------------------------------------------------------------ strategy
def strategy_tab():
    st.subheader("Selling one-month straddles: always, or only when the forecast says vol is expensive")
    bt = load_csv("strategy_monthly.csv", index_col=0, parse_dates=True)
    summ, verdict = load_csv("strategy_summary.csv"), load_csv("strategy_verdict.csv")
    if bt is None:
        return missing("strategy_monthly.csv")
    st.markdown("Straddle priced at an ATM vol mapped from the VIX, delta-hedged daily, held to expiry. "
                "The VIX-to-ATM mapping and the option bid-ask (≈ 2 % of premium) were **measured on the real "
                "SPX options of Part 1**. Rule fixed in advance: sell only if vega × (implied − forecast) "
                "> 2 × bid-ask cost.")
    from volpremium.strategy import STRATEGIES
    fig = go.Figure()
    for s in STRATEGIES:
        fig.add_trace(go.Scatter(x=bt.index, y=bt[s].cumsum(), name=s))
    fig.add_vrect(x0="2021-01-01", x1=str(bt.index[-1].date()), fillcolor="orange", opacity=0.08,
                  annotation_text="holdout", line_width=0)
    fig.update_layout(yaxis_title="Cumulative P&L (% of notional)", height=500)
    st.plotly_chart(fig, **PLOT)
    st.dataframe(summ.round(2), **WIDE)
    st.markdown("**Verdict (kept = better return/risk in both periods, no worse worst month)**")
    st.dataframe(verdict, **WIDE)


# ------------------------------------------------------------------ deep hedging
@st.cache_data
def hedge_surface(cost):
    net = dh.load(ROOT / "models" / f"hedge_net_{cost}bp.pt")
    m = np.linspace(-0.06, 0.06, 61)
    d = np.arange(1, C.MAX_DAYS + 1)
    mm, dd = np.meshgrid(m, d)
    s = torch.tensor(100 * np.exp(mm), dtype=torch.float32).ravel()
    tau = torch.tensor(dd * C.DT, dtype=torch.float32).ravel()
    k, vol = torch.full_like(s, 100.0), torch.full_like(s, 0.16)
    delta = dh.bs_delta(s, k, tau, vol)
    mv = dh.min_variance_delta(s, k, tau, vol)
    with torch.no_grad():
        hedge = net(dh.features(s, k, tau, vol, delta, delta))
    shape = mm.shape
    return 100 * m, d, delta.reshape(shape).numpy(), mv.reshape(shape).numpy(), hedge.reshape(shape).numpy()


def hedging_tab():
    st.subheader("Deep hedging: does a neural network beat the best formulas?")
    cost = st.radio("Hedging cost (bp per trade)", C.COSTS_BP, horizontal=True)
    x, y, delta, mv, hedge = hedge_surface(cost)
    fig = go.Figure()
    fig.add_trace(go.Surface(x=x, y=y, z=delta, colorscale="Greys", opacity=0.35, showscale=False,
                             name="Black-Scholes delta"))
    fig.add_trace(go.Surface(x=x, y=y, z=mv, colorscale="Reds", opacity=0.35, showscale=False,
                             name="Min-variance delta"))
    fig.add_trace(go.Surface(x=x, y=y, z=hedge, colorscale="Viridis", showscale=False, name="Network"))
    fig.update_layout(height=600, title="Hedge chosen when already holding the Black-Scholes delta "
                                        "(grey: Black-Scholes, red: min-variance formula, colour: network)",
                      scene=dict(xaxis_title="Distance to strike (%)", yaxis_title="Trading days left",
                                 zaxis_title="Hedge (delta)"), margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, **PLOT)
    st.markdown("Inputs: distance to strike, time left, current hedge, Black-Scholes delta, implied vol. "
                "Two hidden layers of 32 units, trained on simulated Heston markets only to minimise CVaR 95. "
                "The surface above is the useful way to look inside it: it shows what it learned.")

    metrics, verdict = load_csv("robust_metrics.csv"), load_csv("robust_verdict.csv")
    if metrics is None:
        return missing("robust_metrics.csv")
    gam = RESULTS / "robust_ww_gamma.json"
    if gam.exists():
        st.caption(f"Whalley-Wilmott risk aversion tuned on simulation: {json.loads(gam.read_text())[str(cost)]:g}")
    view = metrics[metrics.cost_bp == cost].pivot(index="method", columns="data", values="cvar95")
    st.markdown("**CVaR 95 (mean loss of the worst 5 % of months, lower is better)**")
    st.dataframe(view.round(3), **WIDE)
    st.markdown("**Network (mean of seeds) vs the best analytic hedge, 95 % block-bootstrap intervals**")
    st.dataframe(verdict[verdict.cost_bp == cost].round(3), **WIDE)
    monthly = load_csv("robust_monthly.csv", parse_dates=["date"])
    if monthly is not None:
        part = monthly[(monthly.cost_bp == cost) & ~monthly.method.str.contains("seed [1-9]", regex=True)]
        fig2 = go.Figure()
        for m, g in part.groupby("method"):
            g = g.sort_values("date")
            fig2.add_trace(go.Scatter(x=g.date, y=g.pnl.cumsum(), name=m))
        fig2.update_layout(title="Short straddle at VIX, real SPY, cumulative P&L by hedging method "
                                 "(option bid-ask excluded)", yaxis_title="% of notional", height=450)
        st.plotly_chart(fig2, **PLOT)


# ------------------------------------------------------------------ log
def log_tab():
    readme = ROOT / "README.md"
    st.markdown(readme.read_text() if readme.exists() else "README.md not found.")


st.title("Volatility Lab")
st.caption("Who earns the S&P 500 volatility risk premium? Surfaces, forecasts, strategy, deep hedging.")
tabs = st.tabs(["Live vol surface", "Vol forecasting (ML)", "Strategy", "Deep hedging", "Research log"])
with tabs[0]:
    surface_tab()
with tabs[1]:
    forecasting_tab()
with tabs[2]:
    strategy_tab()
with tabs[3]:
    hedging_tab()
with tabs[4]:
    log_tab()
