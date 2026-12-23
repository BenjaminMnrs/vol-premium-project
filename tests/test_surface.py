import numpy as np
import pandas as pd
import pytest

from volpremium.options import black_implied_vol, black_price
from volpremium.surface import build_slice, durrleman_g, surface_grid, svi_total_variance

TRUE = (0.004, 0.08, -0.6, 0.02, 0.15)          # raw SVI, realistic equity skew


def synthetic_chain(spot=500.0, years=0.25, rate=0.04, div=0.013, params=TRUE, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    forward = spot * np.exp((rate - div) * years)
    strikes = np.arange(round(spot * 0.7), round(spot * 1.25), 5.0)
    k = np.log(strikes / forward)
    vol = np.sqrt(svi_total_variance(k, *params) / years) * (1 + noise * rng.standard_normal(len(k)))
    d = np.exp(-rate * years)
    def quotes(is_call):
        mid = black_price(forward, strikes, years, vol, d, is_call)
        half = np.maximum(0.01, 0.02 * mid)
        return pd.DataFrame({"strike": strikes, "bid": mid - half, "ask": mid + half})
    return quotes(True), quotes(False), forward


def test_implied_vol_roundtrip():
    vol = np.array([0.08, 0.2, 0.6, 1.5])
    price = black_price(100.0, np.array([80.0, 100, 120, 150]), 0.5, vol, 0.98, np.array([False, True, True, True]))
    iv = black_implied_vol(price, 100.0, np.array([80.0, 100, 120, 150]), 0.5, 0.98,
                           np.array([False, True, True, True]))
    assert np.allclose(iv, vol, atol=1e-8)


def test_slice_recovers_forward_and_smile():
    calls, puts, forward = synthetic_chain()
    s = build_slice(pd.Timestamp("2027-03-19"), calls, puts, spot=500.0, years=0.25, rate=0.04)
    assert s.forward == pytest.approx(forward, rel=1e-6)
    k = np.linspace(-0.2, 0.1, 31)
    fitted = np.sqrt(svi_total_variance(k, *s.params) / 0.25)
    true = np.sqrt(svi_total_variance(k, *TRUE) / 0.25)
    assert np.max(np.abs(fitted - true)) < 0.003          # within 0.3 vol points


def test_noisy_quotes_still_fit_reasonably():
    calls, puts, _ = synthetic_chain(noise=0.01)
    s = build_slice(pd.Timestamp("2027-03-19"), calls, puts, spot=500.0, years=0.25, rate=0.04)
    atm = np.sqrt(svi_total_variance(0.0, *s.params) / 0.25)
    assert atm == pytest.approx(np.sqrt(svi_total_variance(0.0, *TRUE) / 0.25), abs=0.01)


def test_arbitrage_checks():
    k = np.linspace(-0.3, 0.3, 61)
    assert np.all(durrleman_g(k, TRUE) >= 0)              # sensible SVI: no butterfly arbitrage
    bad = (-0.02, 0.5, -0.99, 0.0, 0.01)                  # extreme skew: negative density
    assert np.any(durrleman_g(k, bad) < 0)

    class S:                                              # two slices crossing in total variance
        def __init__(self, years, params):
            self.years, self.params = years, params
    _, _, _, _, calendar = surface_grid([S(0.1, (0.01, 0.1, 0, 0, 0.1)), S(0.2, (0.001, 0.1, 0, 0, 0.1))], k)
    assert calendar[1].any()
