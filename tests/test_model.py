"""Regression tests: metric definitions, invariants, and the numbers quoted in the write-up."""
import numpy as np
import pytest

from bifurcation import spectral_radius
from kappa_regimes import make_p, recurrence_sum
from phase_diagram import DECAYS, LS, order_param
from model import break_count, hump, simulate_break_chain, simulate_hump_chain, simulate_kappa_chain, span_severity


def test_metrics_on_small_windows() -> None:
    assert span_severity([0, 1, 2, 3]) == 0
    assert span_severity([0, 1, 2, 5]) == 2
    assert break_count([0, 1, 2, 3]) == 0
    assert break_count([0, 1, 3, 7]) == 2
    assert break_count([7, 0, 3, 1]) == 2  # order does not matter


def test_break_chain_is_bounded_and_starts_right() -> None:
    L = 8
    good = simulate_break_chain(L=L, T=2000, start="good")
    bad = simulate_break_chain(L=L, T=2000, start="bad")
    assert good[0] == 0 and bad[0] == L - 1
    assert good.min() >= 0 and good.max() <= L - 1


def test_break_chain_rejects_unknown_start() -> None:
    with pytest.raises(ValueError):
        simulate_break_chain(start="oops")  # type: ignore[arg-type]


def test_kappa_regimes_match_write_up() -> None:
    corr = simulate_kappa_chain(make_p(0.60), T=20000, seed=0)
    run = simulate_kappa_chain(make_p(0.30), T=20000, seed=0)
    assert round(float(corr[10000:].mean()), 2) == 0.08
    assert run[-1] == 8105
    assert corr.min() >= 0


def test_recurrence_sum_threshold() -> None:
    assert np.isfinite(recurrence_sum(make_p(0.60)))
    assert recurrence_sum(make_p(0.30)) == np.inf
    assert recurrence_sum(make_p(0.50)) == np.inf  # null-recurrent boundary


def test_startpoint_tail_means_match_write_up() -> None:
    good = simulate_break_chain(L=8, T=400, decay=0.8, seed=1, start="good")
    bad = simulate_break_chain(L=8, T=400, decay=0.8, seed=2, start="bad")
    assert round(float(good[200:].mean()), 2) == 3.09
    assert round(float(bad[200:].mean()), 2) == 2.92


@pytest.mark.parametrize(("decay", "seed", "mean_b", "pi0", "pi_top"), [
    (0.85, 1, 1.87, 0.380, 0.015),
    (0.55, 2, 6.89, 0.001, 0.898),
])
def test_paper_section5_table(decay: float, seed: int, mean_b: float, pi0: float, pi_top: float) -> None:
    b = simulate_break_chain(L=8, T=30000, decay=decay, seed=seed)
    assert round(float(b.mean()), 2) == mean_b
    assert round(float((b == 0).mean()), 3) == pi0
    assert round(float((b == 7).mean()), 3) == pi_top


@pytest.mark.parametrize("L", [1, 2, 3, 4, 8, 12])
def test_stability_threshold_is_L_plus_1(L: int) -> None:
    g_c = L + 1
    assert spectral_radius(0.99 * g_c, L) < 1
    assert spectral_radius(g_c, L) == pytest.approx(1.0, abs=1e-6)
    assert spectral_radius(1.01 * g_c, L) > 1


def test_hump_fixed_point_and_steady_state() -> None:
    assert hump(1.0, 3.7) == 1.0
    s = simulate_hump_chain(g=3.0, L=4, T=3000, init_spread=0.1)  # 3 < L+1 = 5
    assert np.allclose(s[-100:], 1.0)


def test_hysteresis_below_threshold() -> None:
    """L=4, g=0.9*(L+1): small kick settles, large kick sustains an oscillation."""
    g = 0.9 * 5
    small = simulate_hump_chain(g, L=4, T=6000, init_spread=0.001)[-1000:]
    large = simulate_hump_chain(g, L=4, T=6000, init_spread=0.5)[-1000:]
    assert np.log(small).std() < 1e-3
    assert np.log(large).std() > 0.1


def test_self_correcting_share_at_zero() -> None:
    """Write-up: 'with p_min = 0.6, the window is perfect about 93% of the time'."""
    k = simulate_kappa_chain(make_p(0.60), T=20000, seed=0)
    assert round(float((k == 0).mean()), 2) == 0.93


@pytest.mark.parametrize(("L", "expected"), [(4, 0.10), (8, 0.34), (12, 0.84)])
def test_longer_windows_end_up_more_broken(L: int, expected: float) -> None:
    """Write-up: at decay 0.82, Psi = 0.10, 0.34, 0.84 for L = 4, 8, 12 (same seeds as the figure)."""
    i, j = int(np.flatnonzero(LS == L)[0]), int(np.argmin(abs(DECAYS - 0.82)))
    assert round(order_param(L, float(DECAYS[j]), seed=i * 100 + j), 2) == expected


@pytest.mark.parametrize(("window", "kappa", "b"), [
    ([3, 4, 5, 6], 0, 0), ([3, 4, 5, 7], 1, 1), ([3, 4, 5, 9], 3, 1),
    ([3, 5, 7, 9], 3, 3), ([3, 4, 5, 900], 894, 1),
])
def test_site_comparison_table(window: list[int], kappa: int, b: int) -> None:
    """The 'Two ways to score a window' table on the site."""
    assert span_severity(window) == kappa
    assert break_count(window) == b


@pytest.mark.parametrize(("L", "by_count", "by_share"), [(4, 0.10, 0.30), (16, 0.94, 0.49)])
def test_count_vs_share_assumption(L: int, by_count: float, by_share: float) -> None:
    """Write-up and paper Secs. 6 & 11: 'longer is worse' comes from odds depending on the
    NUMBER of breaks; with odds depending on the SHARE broken it mostly disappears."""
    count = simulate_break_chain(L=L, T=20000, decay=0.82, seed=0)[2000:].mean() / (L - 1)
    share = simulate_break_chain(L=L, T=20000, decay=0.82, seed=0, share_ref_L=8)[2000:].mean() / (L - 1)
    assert round(float(count), 2) == by_count
    assert round(float(share), 2) == by_share
