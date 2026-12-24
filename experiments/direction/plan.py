"""Analytic population example only. No fitted models, seed selection or training."""

import csv
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.stats import ncx2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = 0.05
tau2 = -2 * np.log1p(-p)
cut = 1 - 2 * np.log1p(-p) / np.log(0.75)
beta = 0.1 / 2.1


def risk(x):
    # ||U - sqrt(x) Z||^2 / [2(1+x)] is standard exponential.
    if x <= cut:
        return 0.75 * p
    if x == 1:
        return 0.0

    def benefit(t):
        q = ncx2.cdf(2 * tau2 / (1 - x), 2, 2 * (1 + x) * t / (1 - x))
        return max(q - 0.25, 0.0) * np.exp(-t)

    return (
        0.75 * p
        - quad(
            benefit,
            0.0,
            4.0,
            points=[0, 0.001, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1],
            epsabs=1e-11,
        )[0]
    )


def landscape(b, removal):
    c = p * np.sqrt(b)
    d = b - p * p - 0.3 - 0.3 * beta - beta * removal
    x0 = (1 - np.sqrt(1 - 4 * (c / 0.36) ** (2 / 3))) / 2

    def turning(x):
        return 0.18 * x + c * (1 - 2 * x) / np.sqrt(x * (1 - x))

    def loss(x):
        return d * x - 0.09 * x * x - 2 * c * np.sqrt(x * (1 - x))

    pts = [1e-10, x0, 1 - x0, 1 - 1e-10]
    roots = [
        brentq(lambda z: d - turning(z), a, t)
        for a, t in zip(pts, pts[1:])
        if (d - turning(a)) * (d - turning(t)) < 0
    ]
    # Confirm the derivation from the tied population prediction and direct H1.
    arm, obj, comp = np.split(np.eye(6), 3)
    A = np.diag([0.5, 0.5, 0.8, 0.8, 0.5, 0.5])
    D = 0.35 * arm.T + p * obj.T + np.sqrt(b) * comp.T
    noise = np.eye(6) - A @ A.T - D @ D.T - p * (1 - p) * obj.T @ obj
    assert np.linalg.eigvalsh(noise).min() > 0

    def direct(x):
        w = np.vstack((arm, np.sqrt(x) * obj + np.sqrt(1 - x) * comp))
        a = w @ A @ w.T
        return (
            4
            - (a * a).sum()
            - np.square(w @ D).sum()
            - 0.1 * np.trace(a) / 2.1
            + 0.04
            + beta * removal * np.square(w @ comp.T).sum()
        )

    m0 = direct(0.0)
    assert (
        max(abs((direct(x) - m0) / 2 - loss(x)) for x in np.linspace(0, 1, 501)) < 1e-12
    )
    return d, turning(x0), turning(1 - x0), loss, roots


if __name__ == "__main__":
    ink, red, teal, blue = "#16324a", "#b4452d", "#00776b", "#4b63ab"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#90a7ba",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    fig, (a, j) = plt.subplots(1, 2, figsize=(10, 4.1))
    fig.subplots_adjust(left=0.087, right=0.98, wspace=0.31, bottom=0.17, top=0.76)
    fig.text(
        0.026,
        0.90,
        "Selective conditioning can remove a shared-action barrier",
        size=15,
        weight="bold",
    )
    with open("predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "b",
                "removed_contrast",
                "d",
                "lower_fold",
                "upper_fold",
                "root",
                "loss_per_axis",
                "optimal_excess_cost",
            ]
        )
        for b, removal in [(0.35, 0), (0.402, 0), (0.402, 0.2), (0.402, -0.2)]:
            d, lo, hi, loss, roots = landscape(b, removal)
            for r in roots:
                w.writerow([b, removal, d, lo, hi, r, loss(r), risk(r)])
            if b == 0.402 and removal >= 0:
                color = teal if removal else red
                xx = np.linspace(0.025, 0.995, 400)
                a.plot(
                    xx,
                    1000 * loss(xx),
                    lw=2.4,
                    color=color,
                    label="Selective CPA" if removal else "H1 or uniform CPA",
                )
                for i, x in enumerate(roots):
                    a.scatter(
                        x,
                        1000 * loss(x),
                        color=color,
                        s=46,
                        edgecolor="white",
                        zorder=3,
                        marker="X" if i == 1 else "o",
                    )
                    if i != 1:
                        j.scatter(
                            x, risk(x), s=46, color=color, edgecolor="white", zorder=4
                        )
    a.set(
        title="A   One-axis loss landscape", ylabel="Loss relative to x = 0  (× 1,000)"
    )
    a.legend(loc="lower left", fontsize=9)
    a.annotate(
        "Local minimum",
        (0.180, -11.936),
        (0.17, -8.6),
        arrowprops=dict(arrowstyle="->", color=ink),
        fontsize=9,
    )
    z = np.linspace(0, 1, 240)
    j.plot(z, [risk(x) for x in z], color=ink, lw=2.2)
    j.axvline(cut, ls="--", color=blue, lw=1.3)
    j.text(cut - 0.03, 0.009, "Decision boundary\nx = 0.6434", ha="right", color=blue)
    j.set(
        title="B   Bayes cost with two equal fractions",
        ylabel="Excess cost versus observing contact",
        ylim=(-0.001, 0.042),
    )
    for ax in (a, j):
        ax.set(xlabel="Object fraction x", xlim=(0, 1.015))
        ax.grid(axis="y", alpha=0.22)
    for suf in ("png", "pdf"):
        fig.savefig("prediction." + suf, dpi=170, bbox_inches="tight", pad_inches=0.15)
