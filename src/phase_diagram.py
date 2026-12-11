"""Phase diagram: normalized stationary badness <b>/(L-1) over (decay, L)."""
import numpy as np
import numpy.typing as npt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from model import DATA, FIGURES, simulate_break_chain

DECAYS = np.linspace(0.3, 0.98, 14)
LS = np.array([4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32])


def order_param(
    L: int, decay: float, T: int = 4000, burn: int = 1000, seed: int = 0
) -> float:
    """Psi = time-averaged b after burn-in, normalized to [0, 1]."""
    b = simulate_break_chain(L=L, T=T, decay=decay, seed=seed)
    return float(b[burn:].mean()) / (L - 1)


def compute_grid() -> npt.NDArray[np.float64]:
    """Psi on the (L, decay) grid: rows follow LS, columns follow DECAYS."""
    return np.array([
        [order_param(int(L), float(d), seed=i * 100 + j) for j, d in enumerate(DECAYS)]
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
    mesh = ax.pcolormesh(DECAYS, LS, Z, shading="nearest", cmap=cmap, vmin=0, vmax=1,
                         edgecolors=SURFACE, linewidth=1.5)
    cs = ax.contour(DECAYS, LS, Z, levels=[0.5], colors=INK, linewidths=2)
    ax.clabel(cs, fmt={0.5: "half broken"}, fontsize=9, colors=INK)

    # Selective direct labels, so the regions don't rely on colour alone.
    ax.text(0.42, 20, "mostly broken", color=INK, fontsize=12, fontweight="bold", ha="center", va="center")
    ax.text(0.865, 6, "mostly healthy", color=INK, fontsize=12, fontweight="bold", ha="center", va="center")

    ax.set_xlabel("How much each break hurts  (decay: lower = hurts more, higher = gentler)",
                  color=INK_2, fontsize=10)
    ax.set_ylabel("Window length L", color=INK_2, fontsize=10)
    ax.set_yticks(LS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("Longer windows end up more broken", x=0.02, ha="left",
                 color=INK, fontsize=14, fontweight="bold")
    ax.set_title("Long-run share of the window that is broken, by decay and window length",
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
