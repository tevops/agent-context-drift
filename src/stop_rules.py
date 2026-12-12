"""Finite runs: the task ends when the agent has written enough items from a stop set.

An LLM stops by producing an end token, which depends on its context like any other token.
Here the run starts with 3 and ends once the window's history meets a stop rule. An item counts
however it was reached: the agent does not know it skipped. We record, from outside, how long
the run took, whether it hit the step budget, and whether the window was clean when it stopped
(a "done" said on a broken window is a confident wrong answer).
"""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
from matplotlib.figure import Figure

from model import DATA, FIGURES, break_count, q_share

L, BUDGET, RUNS, Q0 = 8, 1000, 1000, 0.95
Q_MINS = np.round(np.arange(0.05, 0.951, 0.1), 2)
JUMP = (2, 6)  # a bad step skips ahead by 2..5, as in the rest of the model


@cache
def is_prime(n: int) -> bool:
    return n >= 2 and all(n % d for d in range(2, int(n**0.5) + 1))


def is_power_of_two(n: int) -> bool:
    return n >= 4 and n & (n - 1) == 0


@dataclass(frozen=True)
class StopRule:
    """Stop once `count` items satisfying `member` were written, optionally only on a coherent window."""

    name: str
    member: Callable[[int], bool]
    count: int = 5
    verified: bool = False  # also require the last 3 items to count up by one

    def done(self, hits: int, window: list[int]) -> bool:
        if hits < self.count:
            return False
        return not self.verified or window[-1] - window[-3] == 2 and window[-1] - window[-2] == 1


RULES = (
    StopRule("15 primes", is_prime, count=15),  # clean run ~50 steps, like the others
    StopRule("5 powers of two", is_power_of_two),
    StopRule("5 multiples of 10", lambda n: n % 10 == 0),
    StopRule("reach 50", lambda n: n >= 50, count=1),
    StopRule("reach 50, last 3 in order", lambda n: n >= 50, count=1, verified=True),
)


def clean_length(rule: StopRule) -> int:
    """Steps a perfect run (3, 4, 5, ...) takes to stop."""
    window, hits = list(range(3 - L, 3)), 0
    for t in range(1, BUDGET + 1):
        x = window[-1] + 1
        window = window[1:] + [x]
        hits += rule.member(x)
        if rule.done(hits, window):
            return t
    raise ValueError(f"{rule.name}: a clean run does not stop within the budget")


def run(rule: StopRule, q_min: float, rng: np.random.Generator) -> tuple[int, bool, bool]:
    """One run: (steps taken, ran out of budget, window clean at the stop)."""
    window, hits = list(range(3 - L, 3)), 0
    for t in range(1, BUDGET + 1):
        good = rng.random() < q_share(break_count(window), L, Q0, q_min)
        x = window[-1] + (1 if good else int(rng.integers(*JUMP)))
        window = window[1:] + [x]
        hits += rule.member(x)
        if rule.done(hits, window):
            return t, False, break_count(window) == 0
    return BUDGET, True, False


def summarize(rule: StopRule, q_min: float, seed: int) -> tuple[float, float, float]:
    """(median steps relative to a clean run, share out of budget, share stopping clean)."""
    rng = np.random.default_rng(seed)
    results = [run(rule, q_min, rng) for _ in range(RUNS)]
    steps = np.array([r[0] for r in results])
    return (float(np.median(steps)) / clean_length(rule),
            float(np.mean([r[1] for r in results])),
            float(np.mean([r[2] for r in results])))


COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # dataviz categorical slots 1-5
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def plot(table: np.ndarray) -> Figure:
    """table[rule, q_min, metric] with metrics as in summarize()."""
    fig = Figure(figsize=(13, 5.0))
    axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.28})
    titles = ("A. How long the run takes\n(median, relative to a perfect run)",
              "B. Runs that never stop\n(out of a 1,000-step budget)",
              "C. Runs that stop on a clean window\n(a 'done' that can be trusted)")
    for m, (ax, title) in enumerate(zip(axes, titles)):
        for r, rule in enumerate(RULES):
            ax.plot(Q_MINS, table[r, :, m], color=COLORS[r], lw=2, marker="o", ms=4, label=rule.name)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("worst-case odds q_min", color=INK_2, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.5, 1, 2, 4, 8], ["0.5×", "1×", "2×", "4×", "8×"])
    axes[0].minorticks_off()
    axes[0].set_ylabel("× the length of a perfect run", color=INK_2)
    axes[1].set_ylim(-0.03, 1.03)
    axes[2].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel("share of runs", color=INK_2)
    axes[2].set_ylabel("share of runs", color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9.5, loc="lower center", ncol=5)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.22)
    fig.suptitle("The stop rule decides whether drifting makes a task longer, shorter or endless",
                 x=0.05, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig


def main() -> None:
    table = np.array([[summarize(rule, float(q), seed=100 * r + j) for j, q in enumerate(Q_MINS)]
                      for r, rule in enumerate(RULES)])
    np.save(DATA / "stop_rules.npy", table)
    for r, rule in enumerate(RULES):
        print(f"{rule.name:26s} clean run {clean_length(rule):3d} steps | q_min " +
              "  ".join(f"{q:.2f}: x{table[r, j, 0]:.1f} out {table[r, j, 1]:.2f} clean {table[r, j, 2]:.2f}"
                        for j, q in enumerate(Q_MINS) if j in (0, 2, 4, 9)))
    out = FIGURES / "stop_rules.png"
    plot(table).savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
