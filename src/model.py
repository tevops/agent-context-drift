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


def q_exp(b: int, q0: float = 0.95, decay: float = 0.85) -> float:
    """P(correct draw | b) = q0 * decay**b  (decreasing in b)."""
    return q0 * decay**b


def simulate_break_chain(
    L: int = 8,
    T: int = 30000,
    q0: float = 0.95,
    decay: float = 0.85,
    seed: int = 0,
    start: Start = "good",
    jump_range: tuple[int, int] = (2, 6),
    share_ref_L: int | None = None,
) -> IntArray:
    """Simulate the FIFO window and return the b_t series.

    start: "good" (contiguous window, b=0) or "bad" (maximally fragmented, b=L-1).
    jump_range: half-open [low, high) range of the jump on an incorrect draw;
    the default (2, 6) gives jump ~ Unif{2,...,5}.
    share_ref_L: if set, the odds depend on the SHARE of the window that is broken
    instead of the number of breaks: b is rescaled to b * (share_ref_L - 1) / (L - 1),
    i.e. the q-curve of a window of length share_ref_L, applied to the broken fraction.
    """
    if start not in ("good", "bad"):
        raise ValueError(f"start must be 'good' or 'bad', got {start!r}")
    rng = np.random.default_rng(seed)
    window = list(range(L)) if start == "good" else [i * 50 for i in range(L)]
    out = np.zeros(T, dtype=np.int_)
    for t in range(T):
        b = break_count(window)
        out[t] = b
        effective_b = b if share_ref_L is None else b * (share_ref_L - 1) / (L - 1)
        if rng.random() < q0 * decay**effective_b:
            x = window[-1] + 1
        else:
            x = window[-1] + int(rng.integers(*jump_range))
        window = window[1:] + [x]  # FIFO: evict head, append tail
    return out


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
