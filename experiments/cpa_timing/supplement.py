"""Decision calibration, paired cases, group sensitivity and exact failure tracking."""

from .plots import *


def tables():
    table = np.load(D / "choices.npz")
    y = np.load(D / "endpoints.npz")
    c = dict(zip(map(tuple, table["columns"]), table["choices"].astype(int)))
    t = np.arange(512)
    out = y["outcomes"]
    large = distances(y["initial"], y["goal"])[:512, 3] >= 20
    res = []
    for s in range(10):
        for n, k in [
            ("CE", "CL"),
            ("CE", "HC"),
            ("CE", "SE"),
            ("CE", "actions"),
            ("CE", "CS"),
            ("CE", "HE"),
            ("CL", "HC"),
            ("HC", "actions"),
        ]:
            for rule in ("switch", "moving", "constant", "native", "fixed"):
                if (k, rule) not in c or (n, rule) not in c:
                    continue
                a, b = [c[m, rule][s, :512] for m in [n, k]]
                d = out[t, a, 9] - out[t, b, 9]
                for name, w in [
                    ("all", np.ones(512, bool)),
                    ("large", large),
                    ("small", ~large),
                ]:
                    res.append(
                        dict(
                            seed=s + 7400,
                            device=int(s >= 6),
                            pair=n + "-" + k,
                            rule=rule,
                            group=name,
                            delta=d[w].mean(),
                            wins=int((d[w] > 0).sum()),
                            losses=int((d[w] < 0).sum()),
                            changed=int((a[w] != b[w]).sum()),
                            one_idle=int(((a[w] == 0) != (b[w] == 0)).sum()),
                            idle_delta=(d[w] * ((a[w] == 0) | (b[w] == 0))).mean(),
                        )
                    )
    x = export("sensitivity", res)
    export("by_device", x.drop(columns="seed"), ["device", "pair", "rule", "group"])
    data = pd.read_csv(D / "curves.csv")
    z = data[data["view"] == "Z"]
    z[z.factor == "rotation"].groupby(["arm", "step"])[
        ["rank", "motion", "r2", "raw", "relative", "error", "weak", "leak"]
    ].mean().to_csv(D / "rotation.csv")
    f = (
        z[z.step == 5017]
        .groupby(["arm", "factor"])[["error", "raw", "relative", "r2"]]
        .mean()
    )
    f.to_csv(D / "factor_means.csv")
    print(
        x[(x.pair == "CE-CL") & (x.rule == "switch") & (x.group == "all")][
            ["seed", "delta", "wins", "losses", "changed", "one_idle"]
        ].to_string(index=False)
    )


def cases():
    rows = read("cases.json")
    if not rows:
        return
    data = np.load(D / "cases.npz")
    fig, axes = plt.subplots(
        len(rows), 5, figsize=(10.8, 2 * len(rows) + 1), squeeze=False
    )
    title(
        fig,
        "Two action choices from the same starting state",
        "First eligible large-motion win and loss, ordered by seed and episode index. Each row replays 25 commands.",
    )
    for i, row in enumerate(rows):
        for j, ax in enumerate(axes[i]):
            ax.imshow(data["images"][i, j])
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(
                    ["Start", "8 commands", "16 commands", "Endpoint", "Goal"][j],
                    fontsize=10,
                )
            if j == 0:
                ax.set_ylabel(
                    f"{LABEL[row['arm']]}\n{row['seed']} · task {row['task']}\n"
                    + ("Success" if row["success"] else "Miss"),
                    color=C[row["arm"]],
                    rotation=0,
                    labelpad=48,
                    va="center",
                    fontsize=10,
                )
    fig.subplots_adjust(
        left=0.14, right=0.99, top=0.85, bottom=0.02, hspace=0.12, wspace=0.06
    )
    save(fig, "examples")


def routing():
    ranking = pd.read_csv(D / "ranking.csv")
    summary = pd.read_csv(D / "summary.csv")
    hf = pd.read_csv(D / "heads.csv")
    names = focus + ["A", "CS", "actions", "rgb"]
    x = (
        summary[summary.split == "fresh"]
        .pivot(index="arm", columns="rule", values="success")
        .loc[names]
    )
    z = (
        ranking[ranking.split == "fresh"]
        .groupby("arm")
        .mean(numeric_only=True)
        .loc[names]
    )
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 5.2), sharey=True)
    title(
        fig,
        "Where does the scorer help?",
        "Fresh episodes. AUC compares successes with failures among nonzero commands within a start. The gate predicts block motion.",
    )
    y = np.arange(len(names))
    for k, format, label in [
        ("native", "x", "Native"),
        ("constant", "^", "Constant"),
        ("switch", "o", "Switched"),
        ("fixed", "s", "H1 weights"),
    ]:
        axs[0].scatter(x[k], y, marker=format, s=31, label=label, zorder=3)
    axs[0].set_yticks(y, [LABEL[n] for n in names])
    axs[0].invert_yaxis()
    axs[0].xaxis.set_major_formatter(PercentFormatter(1, 0))
    axs[0].set_title("Joint success", fontsize=11)
    for ax, k, label in zip(
        axs[1:], ["rank", "motion"], ["Within-start ranking AUC", "Motion gate AUC"]
    ):
        ax.scatter(z[k], y, c=[C[n] for n in names], s=32)
        ax.set_title(label, fontsize=11)
    for ax in axs:
        ax.grid(axis="y", alpha=0.2)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.79, bottom=0.18, wspace=0.13)
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    save(fig, "scorers")


def seeds():
    x = pd.read_csv(D / "paired_seeds.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 5.4), sharey=True)
    title(
        fig,
        "Do the same seeds improve content and decisions?",
        "Early CPA versus late CPA. Positive favors early CPA. Seeds 7406–7409 trained on GPU 1. All heads were fitted on GPU 0.",
    )
    for j, (k, name) in enumerate(
        [
            ("CL", "Success gain  /  pp"),
            ("rotation_CL", "Rotation error reduction"),
            ("agent_CL", "Pusher error reduction"),
        ]
    ):
        a = x[x.contrast == k].sort_values("seed")
        v = a.delta.to_numpy() * (100 if j == 0 else 1)
        ax = axs[j]
        ax.barh(
            np.arange(10),
            v,
            color=[C["CE"] if t > 0 else C["CL"] for t in v],
            height=0.6,
        )
        ax.set_yticks(np.arange(10), list(SEEDS))
        ax.axvline(0, color="#51606a", lw=0.7)
        ax.axhline(5.5, color="#85909a", ls=":")
        ax.set_title(name, fontsize=11)
        ax.grid(axis="x", alpha=0.2)
    axs[0].invert_yaxis()
    fig.subplots_adjust(top=0.79, wspace=0.18)
    save(fig, "seed_effects")


if __name__ == "__main__":
    tables()
    cases()
    routing()
    seeds()
