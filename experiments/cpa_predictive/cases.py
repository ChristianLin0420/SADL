"""Enumerate changed outcomes and plot the first lost and gained paired root."""

from .analyze import *
import hashlib
from .figures import plt, navy, teal, rust, grey, save as render


def contrasts():
    rows = []
    d = pd.concat([pd.read_csv(O / f"synthetic{s}.csv") for s in S])
    for (world, case), g in d.groupby(["world", "case"]):
        a = g.groupby(["method", "seed"])[
            ["arm", "object", "response", "state", "regret"]
        ].mean()
        for method in sorted(set(g.method) - {"joint"}):
            b = a.loc["joint"] - a.loc[method]
            for key in b:
                m, l, h = ci(b[key])
                rows.append(
                    dict(
                        world=world,
                        case=case,
                        base=method,
                        metric=key,
                        estimate=m,
                        low=l,
                        high=h,
                    )
                )
    table(rows, "controlled_contrasts")


def cases():
    rows = []
    plots = {}
    for panel in ["natural", "paired", "conflict"]:
        t = np.load(O.parent / "compatibility" / f"{panel}_truth.npz")
        y = t["y"][..., -1].reshape(len(t["id"]), -1, 32).astype(bool)
        commands = t["actions"]
        start = t["initial"] if panel == "natural" else t["states"]
        for s in S:
            base = np.load(O / f"decision_{s}_101_original.npz")[
                panel + "_refit"
            ].reshape(y.shape)
            joint = np.load(O / f"compiled_{s}_joint_scores.npz")[panel].reshape(
                y.shape
            )
            a, b = [x.argmax(-1) for x in [base, joint]]
            win, alt = [
                np.take_along_axis(y, x[:, :, None], axis=2)[:, :, 0] for x in (a, b)
            ]
            for i in np.where((a != b).any(1))[0]:
                key = int(alt[i].all()) - int(win[i].all())
                sig = hashlib.sha256(
                    start[i].tobytes() + commands[i].tobytes()
                ).hexdigest()
                for pose in range(y.shape[1]):
                    rows.append(
                        dict(
                            seed=s,
                            panel=panel,
                            root=t["id"][i],
                            pose=pose,
                            sha256=sig,
                            before=a[i, pose],
                            after=b[i, pose],
                            won_before=int(win[i, pose]),
                            won_after=int(alt[i, pose]),
                            joint_change=key,
                        )
                    )
                if panel == "paired" and key and key not in plots:
                    j = np.flatnonzero(win[i] != alt[i])[0]
                    plots[key] = (
                        s,
                        t["id"][i],
                        j,
                        base[i, j],
                        joint[i, j],
                        y[i, j],
                        commands[i],
                    )
    table(rows, "switches")
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [1.65, 1]}
    )
    fig.subplots_adjust(
        wspace=0.27, hspace=0.72, left=0.08, right=0.98, bottom=0.15, top=0.89
    )
    for ix, key in enumerate([-1, 1]):
        s, r, j, v, w, ok, cmd = plots[key]
        a, b = axes[ix]
        a.set_title(
            f'{"Loss" if key<0 else "Win"}   /   Seed {s}, root {r}, pose {j+1}',
            fontsize=11,
        )
        a.set_ylabel("Selection score")
        a.scatter(
            np.where(ok)[0],
            np.full(ok.sum(), -0.07),
            s=32,
            color=navy,
            marker="|",
            label="Successful",
        )
        for k, x, col, name in [(0, v, rust, "Original"), (1, w, teal, "Joint")]:
            a.scatter(np.arange(32) + (k - 0.5) * 0.24, x, color=col, s=20, label=name)
            j = x.argmax()
            a.scatter(j + (k - 0.5) * 0.24, x[j], s=85, fc="none", ec=col, lw=1.5)
            z = np.vstack([np.zeros(2), np.cumsum(cmd[j], 0)])
            b.plot(*z.T, c=col, lw=2, label=f"{name} #{j}")
            b.scatter(*z[-1], color=col, s=30)
        a.set_ylim(-0.12, 1.09)
        a.set_xticks([0, 5, 10, 15, 20, 25, 31])
        a.set_xlabel("Shared candidate index")
        b.set_title("Chosen command sums", fontsize=11)
        b.legend(frameon=False, fontsize=8)
        b.set_xlabel("Cumulative input x")
        b.set_ylabel("Input y")
        for ax in [a, b]:
            ax.grid(c="#E3EBED")
    axes[0, 0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -2.15),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    render(fig, "switches")


if __name__ == "__main__":
    contrasts()
    cases()
