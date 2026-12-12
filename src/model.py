"""Core FIFO pattern-completion process and severity metrics.

Alphabet = integers. Window W_t is a FIFO queue of length <= L.
A "correct" draw extends the window by +1 past its max (no new break);
an "incorrect" draw jumps further, creating a break.
"""
import math
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
DATA = ROOT / "data"

IntArray = npt.NDArray[np.int_]
FloatArray = npt.NDArray[np.float64]
Start = Literal["good", "bad"]


def span_severity(window: Sequence[int]) -> int:
    """Metric I: kappa = (max - min) - (|W| - 1). Unbounded, >= 0."""
    return (max(window) - min(window)) - (len(window) - 1)


def break_count(window: Sequence[int]) -> int:
    """Metric II: b = number of gaps > 1 in sorted W. Bounded in 0..L-1."""
    ys = sorted(window)
    return sum(1 for lo, hi in zip(ys, ys[1:]) if hi - lo > 1)


def q_share(b: int, L: int, q0: float = 0.95, q_min: float = 0.3) -> float:
    """P(correct draw | b breaks in a window of L): harm grows with the SHARE broken.

    Slides geometrically from q0 (clean window, share 0) to q_min (fully broken,
    share 1): q = q0 * (q_min / q0) ** (b / (L - 1)). One bad item in a long window
    is diluted; the same item in a short window weighs more.
    """
    share = b / (L - 1) if L > 1 else 0.0
    return q0 * (q_min / q0) ** share


def simulate_break_chain(
    L: int = 8,
    T: int = 30000,
    q0: float = 0.95,
    q_min: float = 0.3,
    seed: int = 0,
    start: Start = "good",
    jump_range: tuple[int, int] = (2, 6),
) -> IntArray:
    """Simulate the FIFO window and return the b_t series.

    The chance of a correct draw is q_share(b, L, q0, q_min).
    start: "good" (contiguous window, b=0) or "bad" (maximally fragmented, b=L-1).
    jump_range: half-open [low, high) range of the jump on an incorrect draw;
    the default (2, 6) gives jump ~ Unif{2,...,5}.
    """
    if start not in ("good", "bad"):
        raise ValueError(f"start must be 'good' or 'bad', got {start!r}")
    rng = np.random.default_rng(seed)
    window = list(range(L)) if start == "good" else [i * 50 for i in range(L)]
    out = np.zeros(T, dtype=np.int_)
    for t in range(T):
        b = break_count(window)
        out[t] = b
        if rng.random() < q_share(b, L, q0, q_min):
            x = window[-1] + 1
        else:
            x = window[-1] + int(rng.integers(*jump_range))
        window = window[1:] + [x]  # FIFO: evict head, append tail
    return out


def q_geometric(share: float, q0: float = 0.95, q_min: float = 0.3) -> float:
    """Chance of a good step as a smooth geometric slide in the share broken (as q_share)."""
    return q0 * (q_min / q0) ** share


def q_logistic(
    share: float, q0: float = 0.95, q_min: float = 0.05, mid: float = 0.5, steep: float = 12.0
) -> float:
    """S-shaped alternative: errors are shrugged off until about `mid` of the window is
    broken, then the chance of a good step drops quickly to q_min."""
    return q_min + (q0 - q_min) / (1.0 + math.exp(steep * (share - mid)))


def simulate_fault_sweep(
    faults: Sequence[float] | FloatArray,
    good_prob: Callable[[float], float],
    L: int = 30,
    T_per: int = 4000,
    burn: int = 1000,
    seed: int = 0,
    jump_range: tuple[int, int] = (2, 6),
) -> FloatArray:
    """Inject outside faults and measure the agent's own error rate, level by level.

    At each fault level x in `faults` (in order), every step is an outside fault with
    probability x (the item jumps, as a tool returning garbage would); otherwise the agent
    writes the item itself and gets it right with probability good_prob(share), where
    share = b / (L - 1) is the share of the window that is broken. The window carries over
    from one level to the next, so sweeping x up and then down reveals hysteresis.
    Returns, per level, the agent's own error rate after `burn` steps.
    """
    rng = np.random.default_rng(seed)
    window = list(range(L))
    out = np.zeros(len(faults), dtype=np.float64)
    for k, x in enumerate(faults):
        own = wrong = 0
        for t in range(T_per):
            if rng.random() < x:
                bad = True
            else:
                bad = rng.random() >= good_prob(break_count(window) / (L - 1))
                if t >= burn:
                    own += 1
                    wrong += bad
            step = int(rng.integers(*jump_range)) if bad else 1
            window = window[1:] + [window[-1] + step]
        out[k] = wrong / own if own else float("nan")
    return out


def exact_share_broken(L: int, q_min: float, q0: float = 0.95) -> float:
    """Exact long-run mean of b/(L-1) for the share-based break chain.

    The state is the pattern of the L-1 gaps (break or not). Each step the oldest gap
    leaves and a new one enters: a break with probability 1 - q_share(b, L, q0, q_min).
    Steps always go up, so b only depends on this pattern. Solved as a linear system.
    """
    n = L - 1
    size = 1 << n
    bits = np.array([bin(s).count("1") for s in range(size)])
    P = np.zeros((size, size))
    for s in range(size):
        good = q_share(int(bits[s]), L, q0, q_min)
        shifted = (s << 1) & (size - 1)  # drop the oldest gap (top bit), make room for the new one
        P[s, shifted] += good
        P[s, shifted | 1] += 1 - good
    A = np.vstack([P.T - np.eye(size), np.ones(size)])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(size), 1.0], rcond=None)[0]
    return float(pi @ bits) / n


def tipping_point(L: int, q0: float = 0.95, tol: float = 1e-6) -> float:
    """The q_min at which the window is, in the long run, half broken on average (bisection)."""
    lo, hi = 1e-9, q0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if exact_share_broken(L, mid, q0) > 0.5 else (lo, mid)
    return (lo + hi) / 2


def simulate_kappa_chain(
    p_func: Callable[[int], float],
    T: int = 20000,
    kappa0: int = 0,
    seed: int = 0,
) -> IntArray:
    """Metric I birth-death chain on {0,1,2,...}, reflecting at 0.

    With probability p(kappa) step down (recovery), otherwise step up.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros(T, dtype=np.int_)
    kappa = kappa0
    for t in range(T):
        out[t] = kappa
        kappa = max(kappa - 1, 0) if rng.random() < p_func(kappa) else kappa + 1
    return out


# --- Bifurcation extension: hump-shaped correction with window-mean feedback ---

TINY = 1e-12  # floor that keeps severity strictly positive (avoids an absorbing 0)


def hump(m: float, g: float) -> float:
    """Hump-shaped (Ricker) correction response with gain g; fixed point m = 1.

    Rises for small window severity m (overcorrection amplifies errors), falls
    for large m (a badly broken window is abandoned and restarted).
    """
    return m * math.exp(g * (1.0 - m))


def simulate_hump_chain(
    g: float,
    L: int = 4,
    T: int = 6000,
    sigma: float = 0.0,
    seed: int = 0,
    init_spread: float = 0.1,
) -> FloatArray:
    """s_{t+1} = hump(mean of last L severities, g) * lognormal noise(sigma).

    The FIFO window acts as the delay line. The steady state s* = 1 loses
    stability at g = L + 1 (see paper Sec. 11). The noise factor has mean 1;
    sigma = 0 gives the deterministic map.
    """
    rng = np.random.default_rng(seed)
    start = 1.0 + init_spread * rng.uniform(-1.0, 1.0, size=L)
    window: deque[float] = deque(start.tolist(), maxlen=L)
    out = np.empty(T, dtype=np.float64)
    for t in range(T):
        s = hump(sum(window) / L, g)
        if sigma > 0:
            s *= math.exp(sigma * rng.standard_normal() - sigma**2 / 2)
        s = max(s, TINY)
        window.append(s)
        out[t] = s
    return out
