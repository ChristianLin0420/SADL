from results import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

blue = "#006992"
green = "#00816b"
red = "#c44e30"
ink = "#152e45"
gray = "#657b8a"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#acbdc8",
        "text.color": ink,
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10,
    }
)


def panels(title, foot, w=0.31):
    f, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    f.subplots_adjust(top=0.75, bottom=0.22, left=0.085, right=0.96, wspace=w)
    f.text(0.054, 0.9, title, fontsize=17, fontweight="bold")
    f.text(0.056, 0.04, foot + "   /   2 × L20Y", fontsize=9, color=gray)
    return f, ax


def save(f, n):
    f.savefig(O / f"{n}.png", dpi=160)
    plt.close(f)


def band(ax, t, y, label, c, adj=0):
    g = t.groupby("step")[y].agg(["mean", "std"])
    x = g.index.values
    v = g["mean"].values
    s = g["std"].values
    ax.fill_between(x, v - s, v + s, color=c, alpha=0.13, lw=0)
    ax.plot(x, v, c=c, lw=1.8)
    ax.plot(100, v[-1], "s", ms=4, c=c)
    ax.text(104, v[-1] + adj, label, va="center", color=c, fontsize=9)
    ax.set_xlim(-2, 149)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Training completed (%)")
    ax.grid(axis="y", alpha=0.2)


def latent_fig():
    d = pd.read_csv(O / "dynamics.csv")
    j = pd.read_csv(O / "jacobian.csv")
    f, (a, b) = panels(
        "Learning the response at one block does not ensure a good rollout",
        "24 matched pairs × 8 random commands   /   Jacobians on first 8 pairs   /   mean ± 1 SD across 3 frozen fits",
    )
    for k, name, c in [
        (1, "5 steps", green),
        (3, "15 steps", blue),
        (5, "25 steps", red),
    ]:
        band(a, d[d.layer == f"free{k}"], "cross_r2", name, c)
    a.axhline(0, ls="--", color=gray, lw=0.8)
    a.set_title("A    Pose × action prediction")
    a.set_ylabel("Latent interaction R²")
    for k, name, c, adj in [
        ("action", "Action", gray, 0),
        ("mixed", "Mixed", blue, 0.2),
        ("secant", "Secant", green, -0.2),
    ]:
        band(b, j[j.kind == k], "rank", name, c, adj)
    b.set_title("B    Differential response spectrum")
    b.set_ylabel("Effective rank (dimensions)")
    save(f, "training")
    f, (a, b) = panels(
        "Which components reach the planning representation?",
        "24 matched pairs × 8 commands   /   3 host fits   /   energy normalized within each row",
    )
    names = [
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
        "free1",
        "free3",
        "free5",
    ]
    for ax, label, keys in [
        (a, "A    Share of centered energy", ["pose", "action", "interaction"]),
        (b, "B    Similarity to the final checkpoint", None),
    ]:
        if keys:
            q = d[d.step == 100].copy()
            q[keys] = q[keys].div(q[keys].sum(1), axis=0)
            v = q.groupby("layer")[keys].mean().loc[names]
            s = q.groupby("layer")[keys].std().loc[names]
        else:
            v = d.groupby(["layer", "step"]).cka.mean().unstack().loc[names]
            s = d.groupby(["layer", "step"]).cka.std().unstack().loc[names]
        ax.imshow(v, cmap="GnBu", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(v.columns)), v.columns)
        ax.set_yticks(range(len(names)), names)
        ax.set_title(label)
        ax.set_xlabel(
            "Within-pair component"
            if keys
            else "Training completed (%)   /   linear CKA"
        )
        for (r, col), val in np.ndenumerate(v.values):
            ax.text(
                col,
                r,
                (f"{val:.2f} ± {s.values[r,col]:.2f}" if keys else f"{val:.2f}"),
                ha="center",
                va="center",
                color="white" if val > 0.65 else ink,
                fontsize=8,
            )
    f.set_size_inches(13, 6.6)
    save(f, "energy")
    a = pd.read_csv(O / "effects_fit.csv")
    f, axes = panels(
        "Interaction error falls while angular prediction remains weak",
        "25 steps   /   224 held-out object pairs and 256 natural starts   /   mean ± 1 SD across 3 fits",
    )
    for ax, (group, kind, key, title) in zip(
        axes,
        [
            (
                "object",
                "interaction",
                "latent",
                "A    Interaction in the planning code",
            ),
            ("natural", "action", "angle", "B    Action effects on block rotation"),
        ],
    ):
        r = a[
            (a.group == group) & (a.axis == key) & (a.kind == kind) & (a.horizon == 5)
        ]
        v = r.groupby("method").r2.agg(["mean", "std"])
        for k, (name, lab) in enumerate(
            zip(
                "ABCDEG",
                ["Host", "MSE", "Same state", "Crossed", "Guarded", "Reversed"],
            )
        ):
            u, t = v.loc[name]
            ax.errorbar(
                k, u, t, fmt="o", color=blue if name in "DE" else gray, capsize=4, ms=7
            )
        ax.axhline(v.loc["A", "mean"], color=gray, ls="--", lw=0.9)
        ax.set_xticks(
            range(6),
            ["Host", "MSE", "Same state", "Crossed", "Guarded", "Reversed"],
            rotation=22,
            ha="right",
        )
        ax.set_title(title)
        ax.set_ylabel("R²")
        ax.grid(axis="y", alpha=0.18)
    save(f, "effects")


def downstream():
    q = pd.read_csv(O / "summary.csv")
    x = q[q.seed == "all"].set_index("method")
    f, (a, b) = panels(
        "Changing the first command can rescue or break a success",
        "256 held-out natural starts   /   16 options   /   fixed 20-step tail, then CEM   /   first hit by step 50",
        0.42,
    )
    lab = {
        "distance_host": "Host cost",
        "distance_B": "MSE",
        "distance_C": "Same state",
        "distance_D": "Crossed",
        "distance_E": "Guarded",
        "mean_host": "Value only",
        "mean_E": "CPA value",
        "selected_host": "Selective H",
        "selected_E": "Selective F",
    }
    v = x.loc[list(lab)]
    idx = np.arange(len(v))
    a.barh(idx, v.wins, color=green, height=0.6)
    a.barh(idx, -v.losses, color=red, height=0.6)
    for k, row in enumerate(v.itertuples()):
        a.text(row.wins + 0.35, k, str(row.wins), va="center")
        a.text(-row.losses - 0.35, k, str(row.losses), ha="right", va="center")
    a.set_xlim(-v.losses.max() - 4, v.wins.max() + 4)
    a.set_yticks(idx, list(lab.values()))
    a.invert_yaxis()
    a.axvline(0, color=ink, lw=0.7)
    a.set_title("A    Paired outcomes against host")
    a.set_xlabel("Lost successes   ←   episodes   →   rescues")
    c = pd.read_csv(O / "coverage.csv")
    for name, color in [("host", gray), ("E", blue), ("C", green)]:
        g = c[c.model == name]
        b.plot(
            g.coverage * 100,
            g.delta * 100,
            "o-",
            ms=5,
            color=color,
            label={"E": "CPA", "host": "Value only", "C": "Same state"}[name],
        )
    b.axhline(0, color=ink, ls="--", lw=0.9)
    b.set_title("B    Intervention thresholds")
    b.set_xlabel("Starts where selection changes (%)")
    b.set_ylabel("Δ success (percentage points)")
    b.legend(frameon=False)
    b.set_ylim(top=0.48)
    save(f, "decisions")
    f, (a, b) = panels(
        "Does the value model rank successful commands?",
        "256 roots   /   4,096 correlated commands   /   observed first hit by 50 steps   /   reliability bins pooled by command",
    )
    bins = pd.read_csv(O / "reliability.csv")
    r = pd.read_csv(O / "ranking.csv")
    for name, color in [("host", gray), ("E", blue), ("C", green)]:
        d = bins[bins.model == name]
        a.plot(
            d.prob,
            d.observed,
            "o-",
            color=color,
            label={"host": "Value only", "E": "CPA", "C": "Same state"}[name],
            ms=4,
        )
        g = r[r.model == name]
        b.plot(g["size"], g.regret * 100, "o-", color=color)
    a.plot([0, 1], [0, 1], "--", color=gray)
    a.legend(frameon=False)
    a.set_xlabel("Mean estimated probability")
    a.set_ylabel("Observed success rate")
    a.set_title("A    Calibration")
    b.set_xticks([2, 4, 8, 16])
    b.set_xlabel("Commands including host")
    b.set_ylabel("Gap to menu oracle (pp)")
    b.set_title("B    Regret of forced mean selection")
    save(f, "calibration")


if __name__ == "__main__":
    latent_fig()
    if (O / "summary.csv").exists():
        downstream()
