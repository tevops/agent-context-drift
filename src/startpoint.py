"""Ergodicity check: same stationary regime from perfect and fragmented starts."""
from matplotlib.figure import Figure

from model import FIGURES, simulate_break_chain

L, DECAY, T = 8, 0.8, 400
BURN = T // 2


def main() -> None:
    good = simulate_break_chain(L=L, T=T, decay=DECAY, seed=1, start="good")
    bad = simulate_break_chain(L=L, T=T, decay=DECAY, seed=2, start="bad")
    print(f"tail mean b: good start {good[BURN:].mean():.2f}, "
          f"bad start {bad[BURN:].mean():.2f}")

    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(good, lw=1.2, label="start: perfect (b=0)")
    ax.plot(bad, lw=1.2, label="start: fragmented (b=L-1)")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$b_t$")
    ax.set_ylim(-0.3, L - 0.7)
    ax.set_title(f"Same stationary regime from either start (L={L}, decay={DECAY})")
    ax.legend()
    fig.tight_layout()
    out = FIGURES / "startpoint.png"
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
