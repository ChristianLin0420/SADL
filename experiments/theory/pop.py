"""Population algebra and finite differences only. No fitted encoders."""

from pathlib import Path
import numpy as np
from math import log, pi
import csv

p = 0.05
k = -(1 - p) * log(1 - p)
h = 2 * k * k
rho = omega = 0.1
d = 0.35 - p * p - 2 * 0.5 * 0.3 - omega * 0.3 / (2 + rho)
threshold = 2 * d / h
I = np.eye(2)
U, V, N = np.split(np.eye(6), 3)
A = np.diag([0.5, 0.5, 0.8, 0.8, 0.5, 0.5])
D = np.column_stack([0.35 * U.T + np.sqrt(0.35) * N.T, p * V.T])
K = np.column_stack([np.zeros((6, 2)), V.T])
noise = np.eye(6) - A @ A.T - D @ D.T - p * (1 - p) * K @ K.T
Q = (U - V).T / np.sqrt(2)
T = -k * K.ravel()[:, None, None] * (Q @ Q.T)
H = (T @ T).sum(0)


def objective(angles, lam):
    b = np.array(angles)[:, None]
    W = (
        np.row_stack([U, np.cos(b) * N + np.sin(b) * V])
        if np.__version__.startswith("1.")
        else np.vstack([U, np.cos(b) * N + np.sin(b) * V])
    )
    cross = np.c_[W @ A @ W.T, W @ D]
    mse = 4 - np.square(cross).sum()
    S = W @ (A + A.T) @ W.T
    noise = 2 * W @ W.T
    energy = -0.5 * np.trace(
        np.linalg.solve(noise + rho * np.eye(4), S)
    ) + 0.5 * rho * np.trace(noise)
    return mse + omega * energy + lam * np.trace((np.eye(6) - W.T @ W) @ H)


if __name__ == "__main__":
    print(
        "h,d,lambda_c, minimum noise eigenvalue",
        h,
        d,
        threshold,
        np.linalg.eigvalsh(noise).min(),
    )
    assert np.linalg.eigvalsh(noise).min() > 0
    rows = []
    for ratio in (0, 0.5, 1, 1.5, 2):
        lam = ratio * threshold
        f0 = objective([0, 0], lam)
        err = []
        for a in np.linspace(0, pi / 2, 101):
            for b in [0, a, pi / 2 - a]:
                x = np.sin([a, b]) ** 2
                err.append(
                    abs(
                        objective([a, b], lam)
                        - f0
                        - ((d - lam * h / 2) * x - 0.09 * x * x).sum()
                    )
                )
        t = 1e-4
        fd = (objective([t, 0], lam) - 2 * f0 + objective([-t, 0], lam)) / t**2
        rows.append(
            [
                ratio,
                lam,
                2 * d - lam * h,
                fd,
                objective([pi / 2, pi / 2], lam) - f0,
                max(err),
            ]
        )
        assert max(err) < 1e-12 and abs(fd - (2 * d - lam * h)) < 1e-6
        print(rows[-1])
    with Path("docs/mh_peira/conditional/theory/evidence/population.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "ratio",
                "lambda",
                "curvature",
                "finite_difference",
                "both_slots_loss_difference",
                "max_formula_error",
            ]
        )
        w.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = "#17324A"
    colors = ["#ad4029", "#C78612", "#435798", "#007569"]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#b1bec6",
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.15))
    fig.subplots_adjust(left=0.086, right=0.98, bottom=0.18, top=0.77, wspace=0.32)
    fig.text(
        0.025,
        0.9,
        "When does a missing object direction start to grow?",
        fontsize=16,
        fontweight="bold",
    )
    for ax, limit, title in zip(
        axs,
        [1, 0.42],
        ["Full rotation into the object subspace", "Near the incumbent solution"],
    ):
        ang = np.linspace(0, limit * pi / 2, 361)
        for r, col in zip([0, 0.5, 1, 1.5], colors):
            l = r * threshold
            delta = np.array([objective([v, 0], l) for v in ang]) - objective([0, 0], l)
            ax.plot(
                np.degrees(ang),
                delta * 1000,
                label=f"{r:g} × threshold",
                color=col,
                lw=2.5,
            )
        ax.set_title(title, loc="left", pad=10, fontsize=11)
        ax.axhline(0, lw=0.9, color=ink, ls="--")
        ax.grid(axis="y", lw=0.6, alpha=0.2)
        ax.set_xlabel("Rotation (degrees)")
    axs[0].legend(loc="lower left", frameon=False, fontsize=9)
    axs[0].set_ylabel("Loss change × 1,000")
    axs[1].set_ylim(-4, 3.7)
    axs[1].annotate(
        "Incumbent barrier",
        xy=(25.4, 3.06),
        xytext=(1, 2.25),
        arrowprops={"arrowstyle": "->", "color": ink},
        fontsize=9,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            Path("docs/mh_peira/conditional/theory/figures") / ("landscape." + ext),
            dpi=170,
            bbox_inches="tight",
            pad_inches=0.15,
        )
