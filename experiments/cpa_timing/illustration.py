"""Deterministic illustration of the timing lemma. No learned weights or simulator data."""

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import expit
import matplotlib.pyplot as plt

start = -0.35
amp = 0.12
windows = [(0, 6), (6, 12), (0, 0)]
t = np.linspace(0, 16, 801)


def flow(k, window):
    out = [start]
    for a, b in zip([0, 6, 12], [6, 12, 16]):
        force = amp * int(window == (a, b))
        times = t[(t > a) & (t <= b)]
        out.extend(
            solve_ivp(
                lambda _, z: k * np.tanh(z / 2) + force,
                (a, b),
                [out[-1]],
                t_eval=times,
                atol=1e-12,
                rtol=1e-11,
            ).y[0]
        )
    return np.array(out)


fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
fig.subplots_adjust(top=0.73, bottom=0.2, left=0.073, right=0.99, wspace=0.12)
z = [t]
for a, k, title in zip(
    ax, [0.36, 0, -0.36], ["Reinforcing drift", "No reinforcement", "Corrective drift"]
):
    ys = [flow(k, w) for w in windows]
    z.extend(ys)
    print(
        title,
        "log-odds at 6",
        *[round(y[300], 5) for y in ys],
        "final shares",
        *[round(expit(y[-1]), 6) for y in ys],
    )
    for y, label, c, ls in zip(
        ys,
        ["Early", "Late", "No intervention"],
        ["#006956", "#243558", "#7d8390"],
        ["-", "--", ":"],
    ):
        a.plot(t, expit(y), color=c, ls=ls, label=label, lw=2.3)
    a.axvspan(12, 16, color="#eef1f4", zorder=-2)
    a.axhline(0.5, ls=":", lw=0.7, color="gray")
    a.axvline(6, ls=":", lw=0.7, color="gray")
    a.set(
        title=title,
        xlim=(0, 16),
        ylim=(0, 1),
        xticks=[0, 6, 12, 16],
        xlabel="Normalized time",
    )
    a.spines[["top", "right"]].set_visible(False)
    assert (
        np.isclose(ys[0][-1], ys[1][-1])
        if not k
        else np.sign(ys[0][-1] - ys[1][-1]) == np.sign(k)
    )
ax[0].set_ylabel("Object share")
fig.legend(
    *ax[0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.51, 1.01),
    ncol=3,
    frameon=False,
)
for ext in ["pdf", "png"]:
    fig.savefig("timing." + ext, dpi=140)
np.savetxt(
    "timing.csv",
    np.stack(z, 1),
    delimiter=",",
    header="time,"
    + ",".join(
        f"{k}_{w}"
        for k in ["positive", "zero", "negative"]
        for w in ["early", "late", "off"]
    ),
    comments="",
)
print("escape time", quad(lambda q: 1 / (0.36 * np.tanh(q / 2) + amp), start, 0)[0])
print(
    "original start drift, with small alpha",
    0.36 * np.tanh(start / 2) + 4 * 0.003 / 2.1 * 0.3,
)
