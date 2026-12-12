"""Phase diagram: long-run share broken <b>/(L-1) over (q_min, L).

Harm grows with the SHARE of the window that is broken (model.q_share), so the
outcome is set by q_min, the chance of a good step on a fully broken window,
and depends only weakly on the window length L.
"""
import numpy as np
import numpy.typing as npt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from model import DATA, FIGURES, simulate_break_chain

QMINS = np.linspace(0.05, 0.8, 16)
LS = np.array([4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32])


def order_param(
    L: int, q_min: float, T: int = 4000, burn: int = 1000, seed: int = 0
) -> float:
    """Psi = time-averaged b after burn-in, normalized to [0, 1]."""
    b = simulate_break_chain(L=L, T=T, q_min=q_min, seed=seed)
    return float(b[burn:].mean()) / (L - 1)


def compute_grid() -> npt.NDArray[np.float64]:
    """Psi on the (L, q_min) grid: rows follow LS, columns follow QMINS."""
    return np.array([
        [order_param(int(L), float(q), seed=i * 100 + j) for j, q in enumerate(QMINS)]
        for i, L in enumerate(LS)
    ])


def main() -> None:
    Z = compute_grid()
    np.save(DATA / "Z.npy", Z)

    plot(Z)


# Diverging palette (dataviz reference ramps): cool = healthy, warm = broken,
# neutral grey at the 0.5 midpoint. Ends lightened to equal lightness (OKLab L 0.75) so
# neither side dominates; colour-blind separation checked (min dE 20 across CVD types).
HEALTHY, MIDPOINT, BROKEN = "#7cb1ec", "#efefef", "#f68e59"
INK, INK_2, SURFACE = "#191919", "#666666", "#ffffff"


def plot(Z: npt.NDArray[np.float64]) -> None:
    cmap = LinearSegmentedColormap.from_list("healthy_broken", [HEALTHY, MIDPOINT, BROKEN])
    fig = Figure(figsize=(7.5, 5.4), facecolor=SURFACE)
    ax = fig.subplots()
    # pcolormesh, not imshow: LS is unevenly spaced, so cells must sit at true L values.
    # White cell edges give the 2px surface gap between fills.
    mesh = ax.pcolormesh(QMINS, LS, Z, shading="nearest", cmap=cmap, vmin=0, vmax=1,
                         edgecolors=SURFACE, linewidth=1.5)
    cs = ax.contour(QMINS, LS, Z, levels=[0.5], colors=INK, linewidths=2)
    ax.clabel(cs, fmt={0.5: "half broken"}, fontsize=9, colors=INK)

    # Selective direct labels, so the regions don't rely on colour alone.
    ax.text(0.10, 20, "mostly\nbroken", color=INK, fontsize=12, fontweight="bold", ha="center", va="center")
    ax.text(0.55, 20, "mostly healthy", color=INK, fontsize=12, fontweight="bold", ha="center", va="center")

    ax.set_xlabel("Chance of a good step when the window is fully broken  (q_min)",
                  color=INK_2, fontsize=10)
    ax.set_ylabel("Window length L", color=INK_2, fontsize=10)
    ax.set_yticks(LS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("The worst case decides; window length matters only a little", x=0.02, ha="left",
                 color=INK, fontsize=14, fontweight="bold")
    ax.set_title("Long-run share of the window that is broken (harm grows with the share of mistakes)",
                 loc="left", color=INK_2, fontsize=10, pad=10)

    cbar = fig.colorbar(mesh, ax=ax, ticks=[0, 0.5, 1], fraction=0.04, pad=0.03)
    cbar.ax.set_yticklabels(["0  always clean", "0.5", "1  always broken"])
    cbar.ax.tick_params(colors=INK_2, labelsize=9, length=0)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    out = FIGURES / "phase_diagram.png"
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
