import numpy as np
import pandas as pd
import pytest

from tests.synthetic import synthetic_market
from volpremium import forecasting as F
from volpremium import strategy as S


def test_target_is_future_realised_variance():
    m = synthetic_market(end="2010-12-31")
    df = F.build_dataset(m)
    t = 300
    expected = np.mean(252 * m.ret.loc[df.index[t]:].iloc[1:22] ** 2)
    assert df.rv_next.iloc[t] == pytest.approx(expected, rel=1e-9)


def test_features_only_use_the_past():
    m = synthetic_market(end="2010-12-31")
    full = F.build_dataset(m)
    cut = F.build_dataset(m.iloc[:400])
    common = cut.index[-1]
    assert np.allclose(full.loc[common, F.ALL_FEATURES], cut.loc[common, F.ALL_FEATURES])


def test_qlike_is_zero_for_a_perfect_forecast():
    assert F.qlike(np.array([0.04]), np.array([0.04]))[0] == pytest.approx(0.0)


def test_diebold_mariano_detects_a_better_model():
    rng = np.random.default_rng(0)
    good, bad = rng.random(2000), rng.random(2000) + 0.2
    t, p = F.diebold_mariano(good, bad, lag=5)
    assert t < 0 and p < 0.01


def test_flat_market_seller_keeps_premium_minus_bid_ask():
    days = pd.bdate_range("2012-01-02", periods=120)
    m = pd.DataFrame({"spy": 100.0, "vix": 0.2, "vix3m": 0.2}, index=days)
    fc = pd.DataFrame({k: 0.0001 for k in S.STRATEGIES[1:]}, index=days)   # forecast: tiny vol, always sell
    bt = S.backtest(m, fc)
    expected = bt.premium * (1 - S.HALF_SPREAD)
    assert np.allclose(bt["Always sell"], expected, atol=1e-3)   # + tiny hedge costs (delta ~0.02)
    assert np.allclose(bt["HAR"], bt["Always sell"])


def test_filter_stays_out_when_forecast_exceeds_implied():
    days = pd.bdate_range("2012-01-02", periods=120)
    m = pd.DataFrame({"spy": 100.0, "vix": 0.2, "vix3m": 0.2}, index=days)
    fc = pd.DataFrame({k: 0.09 for k in S.STRATEGIES[1:]}, index=days)     # forecast 30 % > implied
    assert (S.backtest(m, fc)["HAR"] == 0).all()
