"""Additional plots for controlled changes and physical validation."""

from .figures import *


def traces():
    fig, axs = grid(
        "Controlled responses from the same physical start",
        "H1 at the fork and after two blocks   /   Projected displacement divided by the training feature spread. Larger can still be inaccurate.",
        2,
        3,
    )
    fig.subplots_adjust(wspace=0.35)
    for i, s in enumerate(SEEDS):
        rec = read(f"{s}_pilot")["trials"]
        for j, key in enumerate(["rotation", "agent", "block"]):
            ax = axs[i, j]
            for name, dom, c, ls in [
                ("fork", "physical", muted, "--"),
                ("H2", "physical", teal, "-"),
                ("H2", "shifted", rust, ":"),
            ]:
                d = rec[name][dom]["Z"]
                y = np.array(d[key]["profile"]) / d["train_spread"]
                x = np.arange(41) * [360 / 41, 212 / 40, 172 / 40][j]
                ax.plot(x, y, c=c, ls=ls, lw=1.8)
            ax.set_title(str(s) + "   /   " + ["Rotation", "Pusher", "Block"][j])
            ax.set_ylim(bottom=0)
            if i:
                ax.set_xlabel("Degrees" if j == 0 else "Pixels")
    fig.legend(
        axs[0, 0].lines,
        ["Fork", "H1 endpoint", "H1 on shifted scenes"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.116),
        ncol=3,
    )
    save(
        fig,
        "traces",
        "The block stays fixed in pusher sweeps. The pusher stays fixed in rotation and translation sweeps. Each point averages 24 paths.",
    )


def cases():
    c = read("cases")
    if not c:
        return
    fig, axs = grid(
        "First validation disagreements with opposite outcomes",
        "Rejected CPA proposal and same-parent supervised H1   /   Each trajectory starts at the same pose and uses the same candidate bank.",
        1,
        len(c),
    )
    for j, (name, r) in enumerate(c.items()):
        ax = axs[0, j]
        ax.set_title(f"CPA {name}   /   Seed {r['seed']}, episode {r['episode']}")
        goal = np.array(r["goal"])
        paths = np.array(r["paths"])
        for ix, (z, col) in enumerate(zip(paths, [teal, rust])):
            ax.plot(z[:, 0], z[:, 1], ls="--", color=col, alpha=0.8)
            ax.plot(z[:, 2], z[:, 3], lw=2, color=col)
            ax.scatter(z[-1, [0, 2]], z[-1, [1, 3]], s=33, c=col, zorder=3)
            ang = z[-1, 4]
            ax.plot(
                z[-1, 2] + np.array([0, 24 * np.cos(ang)]),
                z[-1, 3] + np.array([0, 24 * np.sin(ang)]),
                lw=2.5,
                color=col,
            )
        ax.scatter(goal[[0, 2]], goal[[1, 3]], s=95, marker="x", c=ink, zorder=5)
        ax.scatter(
            paths[0, 0, [0, 2]], paths[0, 0, [1, 3]], s=55, ec=ink, fc="white", zorder=4
        )
        x = np.r_[paths[:, :, :4:2].flatten(), goal[[0, 2]]]
        y = np.r_[paths[:, :, 1:4:2].flatten(), goal[[1, 3]]]
        size = max(np.ptp(x), np.ptp(y), 100) / 2 + 45
        ax.set_xlim((x.min() + x.max()) / 2 + size * np.array([-1, 1]))
        ax.set_ylim((y.min() + y.max()) / 2 + size * np.array([1, -1]))
        ax.set_aspect("equal")
        ax.grid(True, color=gray, alpha=0.5)
    fig.legend(
        [
            Line2D([], [], color=c, ls=ls, lw=2)
            for c, ls in [(teal, "-"), (rust, "-"), (dark, "--")]
        ],
        ["CPA proposal", "Matched H1", "Pusher path"],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.13),
    )
    save(
        fig,
        "cases",
        "Circles mark starts and crosses mark goals in pixels. Solid paths track block centers with short final heading ticks. Physical success includes orientation.",
    )


def choices():
    fig, axs = grid(
        "Physical regret across ranked shortlists",
        "Candidate-relative motion supervision is separate from the final decision score. The same 32 candidates are used throughout.",
        1,
        2,
    )
    d = df("decisions")
    q = d.query("visit==2 and arm in ['H','same','C','Cpolicy','R','S']").groupby("arm")
    for j, s in enumerate(SEEDS):
        ax = axs[0, j]
        ax.set_title(f"{s}    /    Top-k physical regret")
        v = read(f"{s}_pilot")
        y = np.load(T / "val_truth.npz")["outcomes"][:, :32, 9]
        scores = np.load(T / f"{s}_scores.npz")
        for k, c, ls in [
            ("C", rust, "-"),
            ("same", dark, "--"),
            ("Cpolicy", teal, ":"),
        ]:
            name = q.get_group(k).query("seed==@s").checkpoint.iloc[0]
            p = (
                scores[name + "_sw"]
                if name != "matched"
                else np.load(T / f"{s}_matched.npz")["sw"]
            )[:, :32]
            order = np.argsort(-p, axis=1, kind="stable")
            best = np.maximum.accumulate(np.take_along_axis(y, order, axis=1), axis=1)
            ax.plot(
                np.arange(1, 17),
                (y.max(1, keepdims=True) - best).mean(0)[:16] * 100,
                c=c,
                ls=ls,
                lw=2.3,
            )
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_ylim(0, 65)
        ax.set_xlabel("Ranked candidates admitted")
        ax.set_ylabel("Missed reachable goals  /  % of all starts")
    fig.legend(
        axs[0, 0].lines,
        ["CPA proposal", "Same-parent H1", "CPA after fallback"],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.116),
    )
    save(
        fig,
        "regret",
        "Only k = 1 is deployed. At larger k, regret assumes an oracle can pick a success anywhere in the shortlist. This measures ranking quality.",
    )


if __name__ == "__main__":
    traces()
    choices()
    cases()
