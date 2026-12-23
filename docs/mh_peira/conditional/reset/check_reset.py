"""Deterministic checks for the proposal. No fitted model or benchmark data."""

import csv, math
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parent


def scores(c, p):
    joint = sum(np.linalg.norm(p @ a @ p) ** 2 for a in c)
    m = sum((a @ a.T + a.T @ a) / 2 for a in c)
    exposed = np.trace(p @ m)
    q = np.eye(len(m)) - p
    gap = (
        sum(np.linalg.norm(q @ a @ p) ** 2 + np.linalg.norm(p @ a @ q) ** 2 for a in c)
        / 2
    )
    np.testing.assert_allclose(exposed - joint, gap, atol=2e-12)
    return joint, exposed, m


def verify():
    rng = np.random.default_rng(711)
    for _ in range(200):
        c = rng.normal(size=(3, 6, 6)) / 5
        u = np.linalg.qr(rng.normal(size=(6, 2)))[0]
        j, e, m = scores(c, u @ u.T)
        v = np.linalg.eigh(m)[1][:, -2:]
        top, upper, _ = scores(c, v @ v.T)
        assert j <= upper + 1e-12 and j - top <= upper - top + 1e-12
        assert (c * c).sum() - top <= 2 * ((c * c).sum() - j) + 1e-12
    c = np.zeros((3, 3, 3))
    c[0, 0, 1] = 0.8
    c[1, 2, 2] = 0.5
    c[2, 0, 0] = 0.1
    j, e, m = scores(c, np.diag([1.0, 0.0, 0.0]))
    np.testing.assert_allclose([j, e], [0.01, 0.33])
    np.testing.assert_allclose(np.diag(m), [0.33, 0.32, 0.25])
    assert np.isclose(scores(c, np.diag([0.0, 0.0, 1.0]))[0], 0.25)
    c = np.array([np.diag([0.6, 0]), np.diag([0, 0.8])])
    for p in np.linspace(0, 1, 101):
        w = np.sqrt([1 - p, p])
        j, e, _ = scores(c, np.outer(w, w))
        np.testing.assert_allclose(
            [j, e], [0.36 * (1 - p) ** 2 + 0.64 * p * p, 0.36 + 0.28 * p]
        )
    for a in [0, 0.5, 0.72, 1]:
        h = 1e-4

        def f(angle):
            w = np.array([np.cos(angle), np.sin(angle)])
            j, e, _ = scores(c, np.outer(w, w))
            return (1 - a) * j + a * e

        np.testing.assert_allclose(
            (f(h) + f(-h) - 2 * f(0)) / h**2, 2 * (a - 0.72), atol=2e-7
        )
    print(
        "200 matrix checks, 101 rotations, 4 curvature checks and adverse example passed."
    )


def dynamics(a):
    def rhs(p):
        return 4 * p * (1 - p) * ((1 - a) * (2 * p - 0.72) + a * 0.28)

    p = 0.01
    for k in range(12001):
        if k % 50 == 0:
            yield (a, k / 1000, p, 0.5 + math.asin(0.8 * math.sqrt(p)) / math.pi)
        h = 0.001
        u = rhs(p)
        v = rhs(p + h * u / 2)
        w = rhs(p + h * v / 2)
        r = rhs(p + h * w)
        p += h * (u + 2 * v + 2 * w + r) / 6


def run():
    verify()
    rows = []
    modes = [0.0, 0.5, 1.0]
    for a in modes:
        rows.extend(dynamics(a))
    with (D / "population.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["exposure", "flow_time", "object_share", "success"])
        writer.writerows(rows)
    tab = np.genfromtxt(D / "population.csv", delimiter=",", names=True)
    z = tab[tab["exposure"] == 1.0]
    np.testing.assert_allclose(
        z["object_share"], 1 / (1 + 99 * np.exp(-1.12 * z["flow_time"])), atol=1e-10
    )
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 4.9))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.24, wspace=0.38)
    ink = "#152f47"
    fig.text(
        0.03,
        0.89,
        "Can a missing factor enter a shared representation?",
        weight="bold",
        color=ink,
        fontsize=18,
    )
    fig.text(
        0.03,
        0.81,
        "Analytic two-mode example   /   Same endpoint values, different gradients near the incumbent",
        fontsize=11,
        color=ink,
    )
    for j, t in enumerate(
        [
            "A    Selection objective",
            "B    Object recovery",
            "C    Binary action success",
        ]
    ):
        ax[j].set_title(t, fontsize=11, loc="left", pad=10, weight="bold", color=ink)
        ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].grid(alpha=0.15)
        ax[j].tick_params(labelsize=9)
    for a, c, name, ls in zip(
        modes,
        ["#be4b2c", "#6277aa", "#007b74"],
        ["Both compressed", "Half exposure", "One side open"],
        ["-", "--", "-"],
    ):
        p = np.linspace(0, 1, 200)
        ax[0].plot(
            p,
            (1 - a) * (0.36 * (1 - p) ** 2 + 0.64 * p**2) + a * (0.36 + 0.28 * p),
            color=c,
            label=name,
            lw=2,
            ls=ls,
        )
        z = tab[tab["exposure"] == a]
        ax[1].plot(z["flow_time"], z["object_share"] * 100, color=c, ls=ls, lw=2)
        ax[2].plot(z["flow_time"], z["success"] * 100, color=c, ls=ls, lw=2)
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set(xlabel="Object share", ylabel="Predictive energy", ylim=(0.2, 0.69))
    ax[1].set(xlabel="Gradient-flow time", ylabel="Object share (%)")
    ax[2].set(
        xlabel="Gradient-flow time", ylabel="Success probability (%)", ylim=(47, 83)
    )
    ax[2].axhline(50, color=ink, ls=":", lw=1)
    ax[2].text(11.7, 51, "Chance 50%", fontsize=8, ha="right")
    fig.text(
        0.03,
        0.079,
        "Population calculation only.  Initial object share 1%   /   Persistence 0.6   /   Action interaction 0.8   /   Two actions",
        color=ink,
        fontsize=10,
    )
    fig.text(
        0.03,
        0.03,
        "The red and dashed curves nearly coincide in B and C. No visual model was trained. This example sacrifices the incumbent.",
        color=ink,
        fontsize=9,
    )
    fig.savefig(D / "mechanism.png", dpi=150)
    fig.savefig(D / "mechanism.pdf")


if __name__ == "__main__":
    run()
