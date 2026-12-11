"""Metric I: self-correcting vs runaway regimes (p_min vs 1/2)."""
import math
from collections.abc import Callable

from model import simulate_kappa_chain

# P(good draw | perfect window). Proxy from BullshitBench v2, where the best frontier
# models push back on ~90-95% of nonsense prompts (https://github.com/petergpt/bullshit-benchmark).
P0 = 0.95
T = 20000


def make_p(p_min: float, lam: float = 0.3) -> Callable[[int], float]:
    """Recovery probability decaying from P0 at kappa=0 to p_min as kappa grows."""

    def p(kappa: int) -> float:
        return p_min + (P0 - p_min) * math.exp(-lam * kappa)

    return p


def recurrence_sum(
    p: Callable[[int], float], kmax: int = 2000, tail_tol: float = 1e-8
) -> float:
    """Truncated sum_k prod_{j<=k} (1-p(j))/p(j); finite iff positive recurrent.

    Returns inf when terms blow up or have not died out by kmax (this catches
    p_min = 1/2, where every term tends to a constant). Unreliable for p_min
    within ~1e-3 of 1/2, where convergence is too slow for kmax terms.
    """
    term, total = 1.0, 0.0
    for k in range(kmax):
        term *= (1 - p(k)) / p(k)
        total += term
        if term > 1e12:
            return math.inf
    return total if term < tail_tol else math.inf


def main() -> None:
    for name, p_min in [("self-correcting", 0.60), ("runaway", 0.30)]:
        p = make_p(p_min)
        kappa = simulate_kappa_chain(p, T=T, seed=0)
        print(
            f"{name:16s} p_min={p_min}: final kappa={kappa[-1]}, "
            f"mean(last {T // 2})={kappa[T // 2:].mean():.2f}, "
            f"recurrence sum={recurrence_sum(p):.4g}"
        )


if __name__ == "__main__":
    main()
