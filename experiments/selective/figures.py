"""Draw figures from source records, no manual replacement of results."""

import numpy as np, pandas as pd
from .screen import E, OLD
from .report import read
import experiments.rank.figures as draw
from experiments.rank.figures import ink, gray, teal, blue, red, setup, save, line, plt
from experiments.use.replay import tasks
from experiments.use.env import sample, advance
from matplotlib.ticker import PercentFormatter

draw.F = E.parent / "figures"
draw.F.mkdir(exist_ok=True)


def pairs(ax, df, names, labels, cols):
    for j, (key, lab, c) in enumerate(zip(names, labels, cols)):
        v = df[key]
        ax.errorbar(j, v.mean(), yerr=v.sem(), color=c, fmt="o", capsize=4, ms=7)
    ax.axhline(0, color=ink, lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.margins(0.17, 0.18)


def forest(a, d, labels, factor=1, family=False):
    for j, r in enumerate(d.itertuples()):
        lo, hi = (r.family_lo, r.family_hi) if family else (r.lo, r.hi)
        c = gray if lo <= 0 <= hi else (red if lo > 0 else teal)
        a.plot([lo * factor, hi * factor], [j, j], color=c, lw=2)
        a.plot(r.mean * factor, j, "o", color=c, ms=7)
    a.axvline(0, color=ink, lw=0.8, ls="--")
    a.set_yticks(range(len(labels)), labels)
    a.invert_yaxis()
    a.margins(0.1, 0.15)


def make():
    z = read("blocks").query("case=='scarce'")
    summary = read("diagnostics")
    fig, (a, b) = setup(
        ["A   Object alignment removed by history", "B   What the projector restores"]
    )
    for g, c, label in [
        ("recent", teal, "Recent contact"),
        ("free", blue, "No recent contact"),
    ]:
        v = z[z.group == g].pivot(index="seed", columns="h", values="obj")
        line(a, v.values, v.columns, label, c)
    v = z.query("group=='all'").pivot(index="seed", columns="h", values="obj_null")
    line(a, v.values, v.columns, "Shifted histories", gray)
    a.set_xticks([1, 5, 10])
    a.set_xlabel("Past commands")
    a.set_ylabel("Mean signed object moment")
    a.legend(fontsize=8)
    pairs(
        b,
        z.query("h==10 and group=='all'"),
        ["filtered", "restored", "leak"],
        ["Filter axes", "Object axes", "Arm axes"],
        [gray, red, blue],
    )
    b.set_ylabel("Mean change in signed moment")
    save(
        fig,
        "01_history",
        "16 archived seeds · ±1 SE · two independent 128-episode fits, 64 scoring episodes · true axes for evaluation only · CPU",
    )
    f, (a, b) = setup(
        [
            "A   Idealized arm-only stationary point",
            "B   Selective minus conventional CPA",
        ],
        (10.9, 4.15),
    )
    t = read("theory")
    for m, c, label in [
        ("H1", gray, "H1"),
        ("CPA", blue, "CPA"),
        ("selective", red, "Selective"),
    ]:
        q = t[t.model == m]
        a.plot(q.actuator, q.K, "o-", color=c, label=label)
    a.axhline(0, ls="--", color=ink, lw=0.9)
    a.set_xlabel("Object action coefficient")
    a.set_ylabel("Profiled angular curvature")
    a.legend(fontsize=8)
    sel = pd.concat(
        [
            summary.query("group==@g and label==@l")
            for g, l in [
                ("direct", "C10"),
                ("ema", "C10"),
                ("direct", "prefix"),
                ("matched", "estimated"),
                ("matched", "oracle"),
                ("matched", "single"),
            ]
        ]
    )
    forest(
        b,
        sel,
        [
            "C10 • primary",
            "C10 • EMA",
            "Prefix",
            "Equal length",
            "True axes*",
            "One step*",
        ],
        1e4,
    )
    b.set_xlabel("One-step change in object R²  (×10⁻⁴)")
    save(
        f,
        "02_update",
        "A: population example · B: 16 seeds, paired 95% bootstrap · last three rows at common length · *diagnostic projector · CPU",
    )
    f, (a, b) = setup(
        [
            "A   Preservation and object readout",
            "B   Historical recovery at recorded checks",
        ]
    )
    old = pd.read_csv(OLD / "scarce_11200_dev_curves.csv")
    for m, c in [("H10", blue), ("C10", teal)]:
        v = old[old.method == m].groupby("step")
        a.errorbar(
            v.arm.mean(),
            v["obj"].mean(),
            yerr=v["obj"].sem(),
            xerr=v.arm.sem(),
            color=c,
            fmt="o-",
            capsize=2,
            ms=4,
            label=m,
        )
    a.set_xlabel("Arm R²")
    a.set_ylabel("Object R²")
    a.legend(fontsize=8, loc="upper right")
    h = read("history")
    for m, c, s in [("H1", gray, 10), ("H10", blue, 7), ("C10", teal, 4)]:
        v = h[h.method == m].groupby("step").joint.mean()
        b.scatter(v.index, v, s=s * s, color=c, label=m)
    b.axvspan(0, 50, alpha=0.1, color=blue)
    b.text(75, 0.62, "No checks between\nupdates 0 and 50", fontsize=9)
    b.set_ylim(-0.01, 1.12)
    b.set_xticks([0, 50, 150, 300, 450])
    b.set_xlabel("Continuation updates")
    b.set_ylabel("Jointly readable donors")
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.legend(fontsize=8, loc="lower right")
    save(
        f,
        "03_recovery",
        "Archived evidence only · A: 16 seeds, ±1 SE, width 3 · B: 68 width-4 donors, low at checks 61 / 0 / 0 / 0 / 0 · no selective fits",
    )
    f, (a, b) = setup(
        ["A   Same choices, different metrics", "B   Initial contact changes the sign"],
        (10.7, 4.15),
    )
    v = summary[summary.group == "all"].set_index("label")
    keys = ["estimate", "projected", "nobackground", "noarm", "arm_fixed", "physical"]
    forest(
        a,
        v.loc[keys].reset_index(),
        [
            "Logged estimate",
            "Simulated proxy",
            "Drop background",
            "Drop arm",
            "Fix arm motion",
            "Object distance",
        ],
    )
    a.set_xlabel("Cost change versus whole code")
    z = read("bridge").query("model=='C10'")
    for j, (label, c) in enumerate([("contact", red), ("free", teal)]):
        vals = z[z.group == label][["projected", "noarm", "physical"]]
        b.bar(
            np.arange(3) + (j - 0.5) * 0.35,
            vals.mean(),
            yerr=vals.sem(),
            width=0.33,
            label=label.capitalize(),
            color=c,
            capsize=3,
        )
    b.axhline(0, color=ink, lw=0.8)
    b.set_xticks([0, 1, 2], ["Proxy", "Drop arm", "Physical*"])
    b.set_ylabel("Cost change versus whole code")
    b.legend(fontsize=8)
    save(
        f,
        "04_proxy",
        "C10 · 16 seeds, 262,144 logged windows · A: paired 95% bootstrap · B: ±1 SE · *goal mapped to object axes for diagnosis",
    )
    f, (a, b) = setup(
        ["A   Value by corrected cost rank", "B   Impact of candidate count"]
    )
    z = read("ranks").query("panel=='balanced' and model=='C10' and order=='corrected'")
    s = read("size").query("panel=='balanced' and model=='C10'")
    for k, c, l in [
        ("predicted", blue, "Predicted"),
        ("projected", teal, "Projected"),
        ("physical", red, "Physical"),
    ]:
        line(
            a,
            z.pivot(index="seed", columns="rank", values=k).values,
            np.arange(1, 33),
            l,
            c,
            None,
        )
        line(b, s.pivot(index="seed", columns="k", values=k).values, np.arange(5), l, c)
    for ax in (a, b):
        ax.axhline(0, color=ink, lw=0.8, ls="--")
        ax.legend(fontsize=8)
    a.set_xlabel("Rank  (1 = lowest cost)")
    a.set_ylabel("Distance relative to bank mean")
    b.set_xlabel("Candidate sequences")
    b.set_xticks(range(5), [2, 4, 8, 16, 32])
    b.set_ylabel("Change versus whole-code choice")
    save(
        f,
        "05_ranks",
        "C10 · 16 seeds × 96 new balanced starts · ±1 SE · 128 independent continuations for projected and physical scores · GPU 0 / CPU",
    )
    f, (a, b) = setup(
        ["A   Override frequency and risk", "B   Physical regret contrasts"],
        (10.8, 4.2),
    )
    z = read("policy")
    z = z[(z.model == "C10") & (~z.policy.isin(["whole", "ensemble", "single"]))]
    for p, c in [("balanced", red), ("natural", blue)]:
        q = z[z.panel == p].groupby("policy")
        v = q.override.mean().sort_values()
        a.errorbar(
            v,
            q.change.mean().loc[v.index],
            xerr=q.override.sem().loc[v.index],
            yerr=q.change.sem().loc[v.index],
            color=c,
            fmt="o-",
            capsize=3,
            label=p.capitalize(),
        )
    a.axhline(0, color=ink, lw=0.8, ls="--")
    a.set_xlabel("Fraction of whole-code actions replaced")
    a.set_ylabel("Change in physical regret")
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a.legend(fontsize=8)
    d = read("paired").iloc[[0, 6, 3, 4, 5]]
    forest(
        b,
        d,
        [
            "C10 balanced",
            "C10 natural",
            "C10 − H10 raw",
            "C10 − H10 chosen",
            "Interaction",
        ],
        family=True,
    )
    b.set_xlabel("Change in physical regret")
    save(
        f,
        "06_risk",
        "16 matched seeds · A: ±1 SE, rightmost point is the frozen rule · B: simultaneous 95% intervals for seven contrasts · GPU 0 / CPU",
    )
    paths()


def paths():
    f, (a, b) = setup(
        ["A   Override reaches the goal", "B   Override loses a success"], (10.5, 4.65)
    )
    d = pd.read_csv(E / "choices.csv.gz").query(
        "model=='C10' and panel=='balanced' and task<32"
    )
    info = dict(np.load(OLD / "scarce_11200.npz"))
    examples = []
    for ax, ok in [(a, True), (b, False)]:
        v = d[
            ((d.distance <= 0.2) == ok) & ((d.base_distance <= 0.2) != ok)
        ].sort_values(["seed", "task"])
        row = v.iloc[0]
        s = int(row.seed)
        i = int(row.task)
        r = info["radius"][s - 11200]
        x, start, gs, goal, u, y, M, _ = tasks(s, "scarce", r, 131)
        rng = np.random.default_rng(s + 132000000)
        state = sample(s, "scarce", r, 131, 32)["states"].reshape(-1, 8)
        gap = np.linalg.norm(state[:, :2] - state[:, 2:4], axis=1) - r
        for mask in (gap < 0, (gap >= 0) & (gap < 0.25), gap >= 0.25):
            p = np.flatnonzero(mask)
            rng.choice(p, 32, replace=len(p) < 32)
        rng.uniform(-np.pi, np.pi, 96)
        rng.normal(size=x.shape)
        np.testing.assert_array_equal(rng.normal(size=u.shape), u)
        traj = [np.repeat(start[:, None], 32, axis=1)]
        for j in range(5):
            traj.append(
                advance(traj[-1], u[:, :, j], r, rng.normal(size=(96, 1, 8)), "scarce")
            )
        np.testing.assert_allclose(traj[-1], y)
        for m, k, c in [
            ("Whole", int(row.base), teal),
            ("Override", int(row.choice), red),
        ]:
            z = np.array(traj)[:, i, k]
            norm = np.linalg.norm(z[-1, 2:4] - gs[0, i, 2:4])
            ax.plot(z[:, 0], z[:, 1], "--.", lw=1, color=c)
            ax.plot(z[:, 2], z[:, 3], "-o", ms=3, color=c, label=f"{m} {norm:.2f}")
            for j, t in enumerate(z):
                examples.append(
                    dict(
                        seed=s,
                        task=i,
                        policy=m,
                        step=j,
                        ax=t[0],
                        ay=t[1],
                        ox=t[2],
                        oy=t[3],
                        gx=gs[0, i, 2],
                        gy=gs[0, i, 3],
                        end=norm,
                    )
                )
        gx, gy = gs[0, i, 2:4]
        ax.add_patch(plt.Circle((gx, gy), 0.2, color=gray, alpha=0.15))
        ax.scatter(gx, gy, marker="*", s=100, color=ink)
        ax.scatter(*start[i, 2:4], s=28, color=ink, zorder=5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"x position  ·  seed {s}, task {i}")
        ax.set_ylabel("y position")
        ax.margins(0.24)
        ax.legend(fontsize=8)
    pd.DataFrame(examples).to_csv(E / "examples.csv", index=False)
    save(
        f,
        "07_paths",
        "First discordant contact case of each sign · C10 · dashed arm, solid object · dot start, star goal · final object distance in legend",
    )


if __name__ == "__main__":
    make()
