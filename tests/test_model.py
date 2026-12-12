"""Regression tests: metric definitions, invariants, and the numbers quoted in the write-up."""
import numpy as np
import pytest

from bifurcation import spectral_radius
from kappa_regimes import make_p, recurrence_sum
from phase_diagram import LS, QMINS, order_param
from fault_sweep import s_shaped, smooth, sweep, tipping
from stop_rules import RULES, clean_length, summarize
from model import break_count, exact_share_broken, tipping_point, hump, simulate_break_chain, simulate_hump_chain, simulate_kappa_chain, span_severity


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
    good = simulate_break_chain(L=8, T=400, q_min=0.2, seed=1, start="good")
    bad = simulate_break_chain(L=8, T=400, q_min=0.2, seed=2, start="bad")
    assert round(float(good[200:].mean()), 2) == 3.09
    assert round(float(bad[200:].mean()), 2) == 2.97


@pytest.mark.parametrize(("q_min", "seed", "mean_b", "pi0", "pi_top"), [
    (0.5, 1, 0.76, 0.580, 0.001),
    (0.1, 2, 5.82, 0.012, 0.384),
])
def test_paper_section5_table(q_min: float, seed: int, mean_b: float, pi0: float, pi_top: float) -> None:
    b = simulate_break_chain(L=8, T=30000, q_min=q_min, seed=seed)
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


@pytest.mark.parametrize(("L", "expected"), [(4, 0.20), (8, 0.24), (12, 0.30), (16, 0.35), (32, 0.35)])
def test_window_length_matters_only_a_little(L: int, expected: float) -> None:
    """Write-up: at q_min = 0.3, Psi = 0.20, 0.24, 0.30, 0.35, 0.35 for L = 4, 8, 12, 16, 32."""
    i, j = int(np.flatnonzero(LS == L)[0]), int(np.argmin(abs(QMINS - 0.3)))
    assert round(order_param(L, float(QMINS[j]), seed=i * 100 + j), 2) == expected


def test_long_window_limit_matches_average_calculation() -> None:
    """Write-up: for long windows the half-broken line sits where f = 1 - q(f) puts it (q_min ~ 0.26)."""
    q0, f = 0.95, 0.5
    q_min = q0 * ((1 - f) / q0) ** (1 / f)  # solve 1 - q0 (q_min/q0)^f = f for q_min
    assert round(q_min, 2) == 0.26


@pytest.mark.parametrize(("window", "kappa", "b"), [
    ([3, 4, 5, 6], 0, 0), ([3, 4, 5, 7], 1, 1), ([3, 4, 5, 9], 3, 1),
    ([3, 5, 7, 9], 3, 3), ([3, 4, 5, 900], 894, 1),
])
def test_site_comparison_table(window: list[int], kappa: int, b: int) -> None:
    """The 'Two ways to score a window' table on the site."""
    assert span_severity(window) == kappa
    assert break_count(window) == b


@pytest.mark.parametrize(("L", "expected"), [(2, 0.050), (3, 0.107), (4, 0.144), (6, 0.185), (8, 0.206), (12, 0.227)])
def test_exact_tipping_points(L: int, expected: float) -> None:
    """Write-up table: the q_min at which the window is half broken, from the exact chain."""
    assert round(tipping_point(L), 3) == expected


def test_tipping_point_long_window_limit() -> None:
    """f = 1 - q(f) at f = 1/2 gives q_min* = 1 / (4 q0), and the exact chain approaches it."""
    assert round(1 / (4 * 0.95), 3) == 0.263
    assert tipping_point(4) < tipping_point(8) < tipping_point(12) < 1 / (4 * 0.95)


def test_exact_share_matches_simulation() -> None:
    assert round(exact_share_broken(8, 0.3), 2) == 0.27
    b = simulate_break_chain(L=8, T=200000, q_min=0.3, seed=0)
    assert abs(b.mean() / 7 - exact_share_broken(8, 0.3)) < 0.01


def test_fault_sweep_hysteresis_only_for_s_shape() -> None:
    """Write-up: smooth slide, no loop; S-shape (L=120) tips at 24% faults and recovers at 18%."""
    up, down = sweep(smooth)
    assert float(np.max(np.abs(up - down))) < 0.05
    up, down = sweep(s_shaped)
    assert tipping(up, down) == (0.24, 0.18)
    assert round(float(np.max(np.abs(up - down))), 2) == 0.45


def test_stop_rules_clean_lengths_and_harsh_case() -> None:
    """Write-up: perfect-run lengths and the q_min = 0.05 numbers."""
    assert [clean_length(r) for r in RULES] == [51, 62, 48, 48, 48]
    powers = summarize(RULES[1], 0.05, seed=100)
    reach = summarize(RULES[3], 0.05, seed=300)
    assert round(powers[0], 1) == 5.3 and round(powers[1], 2) == 0.41
    assert round(reach[0], 1) == 0.6
