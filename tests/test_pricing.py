from math import exp

import pytest

from volpremium.pricing import implied_forward, implied_vol, price_straddle

# Textbook case: S = K = 100, T = 1, r = 5 %, vol = 20 %, no dividends -> call = 10.4506
S, K, T, VOL, R = 100.0, 100.0, 1.0, 0.2, 0.05
CALL = 10.450584
PUT = CALL - S + K * exp(-R * T)
F = S * exp(R * T)


def test_straddle_price_matches_textbook():
    assert price_straddle(S, F, K, T, VOL, R).price == pytest.approx(CALL + PUT, abs=1e-5)


def test_forward_from_put_call_parity():
    assert implied_forward(CALL, PUT, K, R, T) == pytest.approx(F, abs=1e-5)


@pytest.mark.parametrize("vol", [0.06, 0.2, 0.9])
def test_implied_vol_inverts_price(vol):
    price = price_straddle(2000, 2010, 1950, 0.08, vol, 0.01).price
    assert implied_vol(price, 2000, 2010, 1950, 0.08, 0.01) == pytest.approx(vol, abs=1e-9)


def test_implied_vol_rejects_impossible_price():
    assert implied_vol(0.0, S, F, K, T, R) is None


def test_greeks_match_finite_differences():
    q, h = 0.02, 0.01

    def price(s, vol=VOL):
        return price_straddle(s, s * exp((R - q) * T), K, T, vol, R).price

    g = price_straddle(S, S * exp((R - q) * T), K, T, VOL, R)
    assert (price(S + h) - price(S - h)) / (2 * h) == pytest.approx(g.delta, abs=1e-5)
    assert (price(S + h) - 2 * price(S) + price(S - h)) / h ** 2 == pytest.approx(g.gamma, abs=1e-4)
    assert (price(S, VOL + 1e-4) - price(S, VOL - 1e-4)) / 2e-4 == pytest.approx(g.vega, abs=1e-3)


def test_theta_is_gamma_rent():
    g = price_straddle(S, S, K, 0.1, VOL, 0.0)
    assert g.theta == pytest.approx(-0.5 * g.gamma * S ** 2 * VOL ** 2)
