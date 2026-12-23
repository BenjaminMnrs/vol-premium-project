import numpy as np
import pytest
import torch

from volpremium import config as C
from volpremium import deep_hedging as dh
from volpremium.pricing import price_straddle
from volpremium.simulation import heston_implied, simulate_heston


def flat_market(n=3, days=21, vol=0.2):
    paths = torch.full((n, C.MAX_DAYS + 1), 100.0)
    implied = torch.full_like(paths, vol)
    return paths, implied, torch.full((n,), 100.0), torch.full((n,), days, dtype=torch.long)


def test_torch_straddle_matches_scalar_pricer():
    s, k, tau, vol = 103.0, 100.0, 0.1, 0.25
    expected = price_straddle(s, s, k, tau, vol, 0.0)
    t = lambda x: torch.tensor([x])
    assert dh.bs_price(t(s), t(k), t(tau), t(vol)).item() == pytest.approx(expected.price, rel=1e-5)
    assert dh.bs_delta(t(s), t(k), t(tau), t(vol)).item() == pytest.approx(expected.delta, abs=1e-6)


def test_no_move_no_cost_keeps_the_whole_premium():
    sample = flat_market()
    positions = dh.hedge_positions(*sample, "Black-Scholes")
    pnl, fees = dh.seller_pnl(*sample, positions, cost_bp=0)
    premium = dh.bs_price(torch.tensor(100.0), torch.tensor(100.0), torch.tensor(21 * C.DT), torch.tensor(0.2))
    assert torch.allclose(pnl, premium.expand(3))
    assert torch.all(fees == 0)


def test_hedge_is_zero_after_expiry():
    sample = flat_market(days=15)
    positions = dh.hedge_positions(*sample, "Black-Scholes")
    assert torch.all(positions[:, 15:] == 0)


def test_costs_count_entry_rebalancing_and_unwind():
    paths, implied, strike, days = flat_market(n=1, days=3)
    positions = torch.zeros(1, C.MAX_DAYS)
    positions[0, :3] = torch.tensor([0.5, -0.5, 0.5])
    _, fees = dh.seller_pnl(paths, implied, strike, days, positions, cost_bp=10)
    traded = 0.5 + 1.0 + 1.0 + 0.5            # buy, flip, flip, unwind at expiry
    assert fees.item() == pytest.approx(10 / 10_000 * traded * 100)


def test_band_trades_less_than_black_scholes():
    torch.manual_seed(0)
    sample = simulate_heston(2000)
    bs = dh.hedge_positions(*sample, "Black-Scholes")
    band = dh.hedge_positions(*sample, "5-delta band")
    _, fees_bs = dh.seller_pnl(*sample, bs, 10)
    _, fees_band = dh.seller_pnl(*sample, band, 10)
    assert fees_band.mean() < fees_bs.mean()


def test_heston_without_vol_of_vol_is_black_scholes():
    torch.manual_seed(0)
    paths, implied, *_ = simulate_heston(20_000, xi=0.0, kappa=1e-6, vol0_range=(0.2, 0.2 + 1e-9))
    log_ret = torch.log(paths[:, 1:] / paths[:, :-1])
    assert log_ret.std().item() * np.sqrt(252) == pytest.approx(0.2, rel=0.01)
    assert torch.allclose(implied[:, 0], torch.tensor(0.2), atol=1e-4)


def test_heston_implied_tends_to_long_run_vol():
    v = torch.tensor([0.25])
    assert heston_implied(v, torch.tensor([100.0])).item() == pytest.approx(C.THETA ** 0.5, rel=0.02)
    assert heston_implied(v, torch.tensor([1e-3])).item() == pytest.approx(0.5, rel=1e-3)


def test_cvar_is_mean_of_worst_losses():
    pnl = np.arange(-10, 10, dtype=float)       # 20 scenarios, worst 5 % = 1 scenario
    assert dh.cvar(pnl) == pytest.approx(10.0)


def test_min_variance_delta_is_black_scholes_without_vol_of_vol(monkeypatch):
    s, k, tau, vol = (torch.tensor([x]) for x in (102.0, 100.0, 0.08, 0.2))
    monkeypatch.setattr(C, "XI", 0.0)
    assert dh.min_variance_delta(s, k, tau, vol).item() == pytest.approx(dh.bs_delta(s, k, tau, vol).item())


def test_min_variance_delta_hedges_less_when_vol_falls_as_index_rises():
    s, k, tau, vol = (torch.tensor([x]) for x in (100.0, 100.0, 0.08, 0.2))
    assert dh.min_variance_delta(s, k, tau, vol).item() < dh.bs_delta(s, k, tau, vol).item()


def test_whalley_wilmott_without_costs_is_min_variance_delta():
    torch.manual_seed(0)
    sample = simulate_heston(500)
    ww = dh.hedge_positions(*sample, "Whalley-Wilmott", cost_bp=0.0)
    mv = dh.hedge_positions(*sample, "Min-variance delta")
    assert torch.allclose(ww, mv, atol=1e-6)
