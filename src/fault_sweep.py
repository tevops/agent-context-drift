"""Hysteresis test: inject outside faults, sweep the rate up then down, watch the agent's own errors.

Both response curves have the same endpoints (q0 = 0.95 on a clean window, q_min = 0.3 on a
fully broken one); only their shape differs. A smooth slide gives one curve; an S-shaped one
gives a loop: once tipped, the agent stays broken after the faults are turned back down.
"""
from collections.abc import Callable, Iterable

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from model import DATA, FIGURES, q_geometric, q_logistic, simulate_fault_sweep

Curve = Callable[[float], float]
Pair = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
FAULTS = np.round(np.arange(0.0, 0.401, 0.02), 2)
SWEEP = np.concatenate([FAULTS, FAULTS[::-1]])
SEEDS = range(6)
L = 120  # long enough that random swings don't knock the agent between states
S_SHAPE = {"q_min": 0.3, "mid": 0.5, "steep": 12.0}

UP, DOWN = "#257de0", "#f47230"  # dataviz categorical slots 1 and 2
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def smooth(share: float) -> float:
    return q_geometric(share, q_min=0.3)


def s_shaped(share: float) -> float:
    return q_logistic(share, **S_SHAPE)


def sweep(good_prob: Curve, seeds: Iterable[int] = SEEDS) -> Pair:
    """Mean own error rate over seeds: (sweeping up, sweeping down), both indexed like FAULTS."""
    runs = np.array([simulate_fault_sweep(SWEEP, good_prob, L=L, seed=s) for s in seeds])
    mean = runs.mean(axis=0)
    n = len(FAULTS)
    return mean[:n], mean[n:][::-1]


def average_branches(good_prob: Curve) -> list[tuple[float, float]]:
    """Stable solutions of e = x + (1 - x)(1 - q(e)), as (fault rate, own error rate) points."""
    es = np.linspace(0, 1, 2001)
    pts: list[tuple[float, float]] = []
    for x in np.linspace(0, FAULTS[-1], 161):
        g = x + (1 - x) * (1 - np.array([good_prob(e) for e in es])) - es
        for i in np.flatnonzero((g[:-1] > 0) & (g[1:] <= 0)):  # downward crossing = stable
            pts.append((float(x), 1 - good_prob(float(es[i]))))
    return pts


def tipping(up: npt.NDArray[np.float64], down: npt.NDArray[np.float64]) -> tuple[float | None, float | None]:
    """Fault rate where the upward sweep jumps above 50% errors, and where the downward one drops below."""
    jump = next((float(x) for x, y in zip(FAULTS, up) if y > 0.5), None)
    back = next((float(x) for x, y in zip(FAULTS[::-1], down[::-1]) if y < 0.5), None)
    return jump, back


def style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(results: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]) -> Figure:
    fig = Figure(figsize=(13, 4.4))
    axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    share = np.linspace(0, 1, 201)
    ax.plot(share, [smooth(s) for s in share], color=INK, lw=2)
    ax.plot(share, [s_shaped(s) for s in share], color=INK, lw=2, ls="--")
    ax.text(0.03, 0.52, "smooth slide", color=INK, fontsize=10)
    ax.text(0.64, 0.62, "S-shaped", color=INK, fontsize=10)
    ax.set_title("A. The assumption: how errors in the window\nlower the chance of a good step",
                 loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel("share of the window that is broken", color=INK_2)
    ax.set_ylabel("chance of a good step", color=INK_2)
    ax.set_ylim(0, 1)

    for ax, (name, title) in zip(axes[1:], [("smooth", "B. Smooth slide: one path, no memory"),
                                            ("s_shaped", "C. S-shaped: a loop; recovery needs fewer faults than tipping")]):
        up, down = results[name]
        good_prob = smooth if name == "smooth" else s_shaped
        pts = average_branches(good_prob)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=4, color="#bdbdbd", zorder=1,
                   label="average calculation")
        ax.plot(FAULTS, up, color=UP, lw=2, marker="o", ms=5, zorder=3, label="faults rising")
        ax.plot(FAULTS, down, color=DOWN, lw=2, ls="--", marker="o", ms=5, mfc="white", zorder=2,
                label="faults falling")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("outside fault rate (share of steps)", color=INK_2)
        ax.set_ylabel("agent's own error rate", color=INK_2)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=9, loc="lower right" if name == "smooth" else "upper left")

    for ax in axes:
        style(ax)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.14)
    fig.suptitle("Same best and worst case, different shape: only the S-shape gets stuck",
                 x=0.05, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig


def main() -> None:
    results = {"smooth": sweep(smooth), "s_shaped": sweep(s_shaped)}
    # shape (curve: smooth, s_shaped) x (direction: up, down) x FAULTS
    np.save(DATA / "fault_sweep.npy", np.array([[up, down] for up, down in results.values()]))
    for name, (up, down) in results.items():
        gap = float(np.max(np.abs(up - down)))
        print(f"{name:9s} largest up/down gap {gap:.2f}; tips up at {tipping(up, down)[0]}, "
              f"recovers on the way down at {tipping(up, down)[1]}")
    out = FIGURES / "fault_sweep.png"
    plot(results).savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
