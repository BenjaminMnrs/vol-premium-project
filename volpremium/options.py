"""Black-76 pricing of single European options on a forward, vectorised with numpy."""
import numpy as np
from scipy.special import ndtr


def black_price(forward, strike, years, vol, discount, is_call):
    """Price of a call (is_call=True) or put on a forward F, discounted by `discount`."""
    forward, strike, years, vol = map(np.asarray, (forward, strike, years, vol))
    spread = vol * np.sqrt(years)
    d1 = np.log(forward / strike) / spread + 0.5 * spread
    d2 = d1 - spread
    call = forward * ndtr(d1) - strike * ndtr(d2)
    put = strike * ndtr(-d2) - forward * ndtr(-d1)
    return discount * np.where(is_call, call, put)


def black_implied_vol(price, forward, strike, years, discount, is_call, low=1e-3, high=5.0, iters=80):
    """Implied volatility by bisection, element by element. NaN where no vol fits."""
    price = np.asarray(price, dtype=float)
    lo = np.full(price.shape, low)
    hi = np.full(price.shape, high)
    p_lo = black_price(forward, strike, years, lo, discount, is_call)
    p_hi = black_price(forward, strike, years, hi, discount, is_call)
    ok = (price > p_lo) & (price < p_hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = black_price(forward, strike, years, mid, discount, is_call) > price
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)
