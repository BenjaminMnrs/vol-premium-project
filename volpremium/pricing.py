"""Black-Scholes pricing for an ATM straddle (one call + one put, same strike).

Pure-Python, scalar version: the exact maths used by the QuantConnect backtest.
Works with the forward price implied by the options themselves, so dividends
never need to be estimated.
"""
from collections import namedtuple
from math import erf, exp, log, pi, sqrt

Straddle = namedtuple("Straddle", "price delta gamma vega theta")


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2 * pi)


def implied_forward(call: float, put: float, strike: float, rate: float, years: float) -> float:
    """Put-call parity: C - P = exp(-rT) (F - K)."""
    return strike + (call - put) * exp(rate * years)


def price_straddle(spot: float, forward: float, strike: float, years: float,
                   vol: float, rate: float) -> Straddle:
    """Price and Greeks per unit of underlying. Theta is per year."""
    discount = exp(-rate * years)
    carry = discount * forward / spot          # equals exp(-qT), q = dividend yield
    spread = vol * sqrt(years)
    d1 = log(forward / strike) / spread + 0.5 * spread
    d2 = d1 - spread

    price = discount * (forward * (2 * norm_cdf(d1) - 1) - strike * (2 * norm_cdf(d2) - 1))
    delta = carry * (2 * norm_cdf(d1) - 1)
    gamma = 2 * carry * norm_pdf(d1) / (spot * spread)
    vega = 2 * spot * carry * norm_pdf(d1) * sqrt(years)
    theta = -0.5 * gamma * spot ** 2 * vol ** 2  # Ito: the gamma "rent"
    return Straddle(price, delta, gamma, vega, theta)


def implied_vol(price: float, spot: float, forward: float, strike: float,
                years: float, rate: float):
    """Volatility that reproduces the market price (bisection). None if impossible."""
    low, high = 0.005, 4.0
    if not (price_straddle(spot, forward, strike, years, low, rate).price
            < price
            < price_straddle(spot, forward, strike, years, high, rate).price):
        return None
    for _ in range(60):
        middle = 0.5 * (low + high)
        if price_straddle(spot, forward, strike, years, middle, rate).price < price:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)
