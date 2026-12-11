"""Bifurcation extension: steady -> oscillating flip as correction gain g rises.

Map: s_{t+1} = m_t * exp(g (1 - m_t)), m_t = mean of the last L severities.
Linear theory (paper Sec. 11): the steady state s* = 1 is stable iff g < L + 1.
Numerics: for L >= 2 the flip is abrupt, and a large oscillation already
coexists with the stable steady state below g = L + 1 (hysteresis).

Outputs:
  figures/bifurcation.png  long-run severity vs g, for L in (1, 4), sigma in (0, 0.05)
  figures/onset.png        peak severity vs g / (L + 1) after a small vs a large kick
"""
import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure

from model import FIGURES, simulate_hump_chain

PANEL_LS = (1, 4)
PANEL_SIGMAS = (0.0, 0.05)
ONSET_LS = (1, 2, 4, 8)
SMALL_KICK, LARGE_KICK = 0.001, 0.5  # initial window spread around s* = 1
OSCILLATING = 0.1  # std of log-severity above which a run counts as oscillating


def spectral_radius(g: float, L: int) -> float:
    """Largest |z| solving L z^L = (1 - g)(z^{L-1} + ... + 1): linearization at s* = 1."""
    coeffs = np.concatenate(([float(L)], np.full(L, g - 1.0)))
    return float(np.abs(np.roots(coeffs)).max())


def tail(
    g: float, L: int, sigma: float = 0.0, kick: float = SMALL_KICK,
    T: int = 6000, keep: int = 1000, seed: int = 0,
) -> npt.NDArray[np.float64]:
    """Last `keep` values of a length-T run (the earlier part is burn-in)."""
    return simulate_hump_chain(g, L=L, T=T, sigma=sigma, seed=seed, init_spread=kick)[-keep:]


def oscillates(g: float, L: int, kick: float) -> bool:
    return float(np.log(tail(g, L, kick=kick)).std()) > OSCILLATING


def first_oscillating(L: int, kick: float, ratios: npt.NDArray[np.float64]) -> str:
    """Smallest g on the grid whose run oscillates, as a string."""
    for r in ratios:
        if oscillates(float(r) * (L + 1), L, kick):
            return f"{r * (L + 1):.2f}"
    return "none"


def plot_bifurcation() -> None:
    fig = Figure(figsize=(10, 7))
    axes = fig.subplots(len(PANEL_SIGMAS), len(PANEL_LS), sharey=True)
    for row, sigma in enumerate(PANEL_SIGMAS):
        for col, L in enumerate(PANEL_LS):
            ax = axes[row, col]
            for g in np.linspace(0.5, 1.6 * (L + 1), 240):
                ys = tail(float(g), L, sigma, T=3000, keep=150)
                ax.plot(np.full_like(ys, g), ys, ",", color="black", alpha=0.5)
            ax.axvline(L + 1, color="tab:red", ls="--", lw=1, label=f"g = L+1 = {L + 1}")
            ax.set_yscale("log")
            ax.set_title(f"L = {L}, sigma = {sigma}")
            ax.set_xlabel("correction gain g")
            ax.legend(loc="upper left", fontsize=8)
        axes[row, 0].set_ylabel("long-run severity $s_t$")
    fig.suptitle("Long-run severity vs gain (start: small kick; floor 1e-12 at the bottom)")
    fig.tight_layout()
    out = FIGURES / "bifurcation.png"
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


def plot_onset() -> None:
    fig = Figure(figsize=(7.5, 4.8))
    ax = fig.subplots()
    ratios = np.linspace(0.5, 1.3, 81)
    print(f"{'L':>3} {'theory g_c':>11} {'osc. from (small kick)':>23} {'osc. from (large kick)':>23}")
    for L, color in zip(ONSET_LS, ("tab:blue", "tab:orange", "tab:green", "tab:purple")):
        for kick, ls in ((SMALL_KICK, "-"), (LARGE_KICK, "--")):
            peaks = [float(tail(float(r) * (L + 1), L, kick=kick).max()) for r in ratios]
            label = f"L = {L}" if kick == SMALL_KICK else None
            ax.plot(ratios, peaks, ls=ls, color=color, lw=1.4, label=label)
        print(f"{L:>3} {L + 1:>11} {first_oscillating(L, SMALL_KICK, ratios):>23} "
              f"{first_oscillating(L, LARGE_KICK, ratios):>23}")
    ax.axvline(1.0, color="tab:red", ls=":", lw=1, label="theory: g = L+1")
    ax.plot([], [], "k-", label=f"small kick ({SMALL_KICK})")
    ax.plot([], [], "k--", label=f"large kick ({LARGE_KICK})")
    ax.set_yscale("log")
    ax.set_xlabel("g / (L + 1)")
    ax.set_ylabel("peak long-run severity")
    ax.set_title("Hysteresis: for L >= 2 a large kick oscillates below g = L+1")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = FIGURES / "onset.png"
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


def main() -> None:
    print("spectral radius at g/(L+1) = 0.99, 1.00, 1.01 (theory: <1, =1, >1)")
    for L in ONSET_LS:
        radii = [spectral_radius(r * (L + 1), L) for r in (0.99, 1.0, 1.01)]
        print(f"  L={L}: " + ", ".join(f"{x:.6f}" for x in radii))
    plot_onset()
    plot_bifurcation()


if __name__ == "__main__":
    main()
