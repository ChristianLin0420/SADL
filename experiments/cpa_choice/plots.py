"""Plots derived exclusively from saved measurements."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from evaluate import B, O
from analyze import marks

ink = "#142D44"
blue = "#006E95"
green = "#008469"
orange = "#C54C25"
gray = "#697D90"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#C2CCD2",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "font.family": "DejaVu Sans",
    }
)


def save(fig, title, footer, name):
    fig.suptitle(title, x=0.055, y=0.97, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.056, 0.037, footer, fontsize=9, color=gray)
    fig.savefig(O / (name + ".png"), dpi=165)
    plt.close(fig)


def curves(ax, g, field, items):
    for key, label, c, adj in items:
        a = g.loc[g.layer == key].groupby("step")[field].agg(["mean", "std"])
        x = a.index.values
        y = a["mean"].values
        s = a["std"].values
        ax.fill_between(x, y - s, y + s, color=c, alpha=0.12, lw=0)
        ax.plot(x, y, color=c, lw=1.9)
        ax.plot(100, y[-1], "s", color=c, ms=4)
        ax.text(
            104, y[-1] + adj, f"{label}  {y[-1]:.2f}", color=c, va="center", fontsize=9
        )
    ax.set_xlim(-2, 146)
    ax.set_ylim(-0.38, 1.08)
    ax.grid(axis="y", alpha=0.22)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Training completed (%)")
    ax.axhline(0, color=gray, lw=0.8)
    ax.set_ylabel("Conditional R²")


def latent():
    g = pd.read_csv(B / "geometry.csv")
    g.to_csv(O / "geometry.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.2, wspace=0.22)
    curves(
        ax[0],
        g,
        "block",
        [
            ("enc", "CLS", green, 0.025),
            ("code", "Code", blue, 0),
            ("free5", "5 blocks", orange, -0.033),
        ],
    )
    curves(
        ax[1],
        g,
        "arm",
        [("code", "Code", blue, 0.022), ("free5", "5 blocks", orange, -0.055)],
    )
    ax[0].set_title("A    Block position and orientation")
    ax[1].set_title("B    Pusher position")
    save(
        fig,
        "Object readout improves throughout training, with a gap after projection",
        "PushT   /   934 probe-fit and 935 evaluation episodes   /   mean ± 1 SD over 3 host fits   /   5 action blocks = 25 primitives   /   2 × L20Y",
        "latent",
    )
    labels = [
        "cls3",
        "pool3",
        "cls6",
        "pool6",
        "cls9",
        "pool9",
        "cls12",
        "pool12",
        "enc",
        "code",
        "teacher",
        "free1",
        "free3",
        "free5",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    fig.subplots_adjust(left=0.12, right=0.975, wspace=0.14, bottom=0.17, top=0.81)
    for l, (ax, key) in enumerate(zip(axes, ["block", "arm"])):
        d = g.groupby(["layer", "step"])[key].agg(["mean", "std"]).loc[labels]
        v = d["mean"].unstack().loc[labels].values
        sd = d["std"].unstack().loc[labels].values
        ax.imshow(v, cmap="GnBu", aspect="auto", vmin=-0.3, vmax=1)
        ax.set_yticks(range(len(labels)), labels if not l else [""] * len(labels))
        ax.set_xticks(range(len(marks)), marks)
        ax.set_xlabel("Training completed (%)")
        ax.set_title(
            "A    Block conditional R²" if not l else "B    Pusher conditional R²"
        )
        for (r, c), val in np.ndenumerate(v):
            ax.text(
                c,
                r,
                f"{val:.2f}\n±{sd[r,c]:.2f}",
                color="white" if val > 0.62 else ink,
                ha="center",
                va="center",
                fontsize=7.2,
                fontfamily="DejaVu Sans Mono",
            )
    save(
        fig,
        "Layer and rollout readouts across nine checkpoints",
        "PushT   /   mean ± 1 SD over 3 host fits   /   identical episode groups and 192-D features   /   CLS and patch mean before final norm   /   2 × L20Y",
        "map",
    )


def outcomes():
    g = pd.read_csv(O / "summary.csv")
    g = g[~g.train & (g.source == "natural")].set_index("method")
    labels = {
        "host": "Frozen host",
        "rescore": "Host reranking",
        "existing": "Existing forecast + PSD",
        "restricted": "Code input + PSD",
        "extended": "Pre-projector + PSD",
        "block6": "Block 6 + PSD",
        "extended_iso": "Pre-projector + isotropic",
        "extended_contrast": "Response loss",
        "extended_ordinal": "Ordinal loss",
        "extended_margin": "Margin loss",
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(left=0.195, right=0.97, top=0.76, bottom=0.2, wspace=0.57)
    ax = axes[0]
    x = np.arange(len(labels))
    a = g.loc[list(labels)]
    ax.barh(x, a.wins, color=green, height=0.65)
    ax.barh(x, -a.losses, color=orange, height=0.65)
    for i, (_, v) in enumerate(a.iterrows()):
        ax.text(
            -v.losses - 0.25, i, str(int(v.losses)), va="center", ha="right", fontsize=9
        )
        ax.text(v.wins + 0.25, i, str(int(v.wins)), va="center", fontsize=9)
        ax.text(
            1.03,
            i,
            f"{v.delta*100:+.1f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            color=blue,
            fontfamily="DejaVu Sans Mono",
        )
    ax.set_xlim(-a.losses.max() - 2, a.wins.max() + 2)
    ax.axvline(0, color=ink, lw=1)
    ax.set_yticks(x, list(labels.values()))
    ax.invert_yaxis()
    ax.set_title("A    Paired outcomes vs frozen host")
    ax.set_xlabel("Lost successes   ←   episode count   →   rescues")
    ax.text(1.03, 1.02, "Δ pp", transform=ax.transAxes, color=blue)
    games = pd.concat([pd.read_csv(O / f"game{k}.csv") for k in range(3)])
    ax = axes[1]
    for k, (_, v) in enumerate(games.iterrows()):
        color = blue if v.variant == "extended" else gray
        ax.plot([v.lower, v.upper], [k, k], lw=2, color=color, marker="|", ms=9)
    ax.axvline(0, color=orange, ls="--")
    ax.grid(axis="x", alpha=0.2)
    ax.set_yticks(
        range(len(games)),
        [str(r.seed) + "  " + r.variant for r in games.itertuples()],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_title("B    Bounds on worst training margin")
    ax.set_xlabel("Standardized goal cost   /   positive is feasible")
    save(
        fig,
        "Can an extra predictive distance improve the first action?",
        f"PushT   /   {int(a.iloc[0].n)} held-out natural starts across 3 hosts   /   one draw per root   /   no retuning   /   16 choices   /   baseline {100*a.iloc[0].success:.1f}%   /   2 × L20Y",
        "decision",
    )


def twins():
    roots = pd.read_csv(O / "roots.csv")
    j = int(roots[roots.same_queue == 1].root.min())
    a = np.load(B / f"root{j}.npz")
    b = np.load(B / f"common{j}.npz")
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.8))
    fig.subplots_adjust(left=0.08, right=0.94, bottom=0.41, top=0.79)
    for ax, img, title in zip(
        axes, [*a["init"], a["aim"]], ["Pose A", "Pose B", "Same goal"]
    ):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title)
    ax = fig.add_axes([0.15, 0.18, 0.7, 0.16])
    q = b["hits"]
    from matplotlib.colors import ListedColormap

    ax.imshow(q > 0, aspect="auto", cmap=ListedColormap(["#E6EDF1", green]))
    for (r, c), v in np.ndenumerate(q):
        ax.text(
            c,
            r,
            str(v) if v else "–",
            ha="center",
            va="center",
            color="white" if v else gray,
        )
    ax.set_yticks([0, 1], ["Pose A", "Pose B"])
    ax.set_xticks(range(16), range(1, 17))
    ax.set_xlabel("Shared first command ID")
    save(
        fig,
        "A change in block pose can require a different first action",
        f"PushT pair {j}   /   earliest surviving example by ID   /   same 20 queued primitives and replanning noise   /   green gives first-hit step out of 50",
        "twins",
    )


if __name__ == "__main__":
    import sys

    latent()
    if len(sys.argv) == 1:
        outcomes()
        twins()
