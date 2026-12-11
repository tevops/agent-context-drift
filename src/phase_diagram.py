"""Phase diagram: normalized stationary badness <b>/(L-1) over (decay, L)."""
import numpy as np
import numpy.typing as npt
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

    fig = Figure(figsize=(7, 5.2))
    ax = fig.subplots()
    # pcolormesh, not imshow: LS is unevenly spaced, so cells must sit at true L values.
    mesh = ax.pcolormesh(DECAYS, LS, Z, shading="nearest",
                         cmap="RdYlGn_r", vmin=0, vmax=1)
    fig.colorbar(mesh, ax=ax).set_label(r"$\langle b\rangle/(L-1)$  (0 healthy, 1 saturated)")
    cs = ax.contour(DECAYS, LS, Z, levels=[0.5], colors="black", linewidths=1.8)
    ax.clabel(cs, fmt={0.5: "boundary"}, fontsize=9)
    ax.set_xlabel(r"decay rate of $q(b)=q_0\,\mathrm{decay}^b$ (higher = slower recovery decay)")
    ax.set_ylabel("window length L")
    ax.set_title("Phase diagram of stationary badness")
    fig.tight_layout()
    out = FIGURES / "phase_diagram.png"
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
