"""Primary and secondary rules. Positive differences always favor treatment."""

from experiments.pusht_replication.analysis import summarize

CONTRASTS = ["EW", "EA", "ES", "EC", "DE", "DA", "WA", "SA", "CA"]
METRICS = [
    "Z_agent_error",
    "Z_block_error",
    "H_agent_error",
    "H_block_error",
    "action_preference",
    "fork_assignment",
    "action_displacement_error",
    "fork_rmse",
    "success",
    "xy_error",
    "angle_error",
    "excitation",
    "transmission",
    "energy",
]
METRICS += [
    s + "_" + name
    for s in "ZH"
    for name in [
        "agent",
        "block",
        "orientation",
        "rbf_agent",
        "rbf_block",
        "rbf_orientation",
        "rho_full",
        "rho_agent",
        "rho_block",
        "rho_angle",
        "rho_near_agent",
        "rho_near_block",
        "inv_pair",
        "inv_start",
        "inv_gain",
        "rank",
        "agent_flat",
        "block_flat",
    ]
]


def direction(m):
    return -1 if m.endswith(("_error", "_flat")) or m in ("fork_rmse", "energy") else 1


def delta(t, contrast, metric):
    x, y = contrast
    tab = t.pivot(index="seed", columns="arm", values=metric)
    assert list(tab.index) == list(range(4100, 4110))
    return direction(metric) * (tab[x] - tab[y])


def decide(t):
    def effect(c, m):
        return summarize(delta(t, c, m).values)

    def passes(c):
        d = effect(c, "Z_agent_error")
        return d["mean"] >= 0.05 and d["positive"] >= 7 and d["lower"] > 0

    guards = {}
    flags = []
    for arm in "ED":
        c = arm + "A"
        b = effect(c, "Z_block_error")
        guards[arm] = dict(
            block=min(b["mean"], b["median"], b["loo_min"]) >= -0.05,
            position=effect(c, "Z_block")["mean"] >= -0.05,
            orientation=effect(c, "Z_orientation")["mean"] >= -0.05,
            assignment=effect(c, "fork_assignment")["mean"] > 0,
            planning=effect(c, "success")["mean"] >= -0.05,
        )
        for site in "ZH":
            for target in ["block", "orientation", "agent"]:
                for seed, value in delta(t, c, site + "_" + target).items():
                    if value < -0.1:
                        flags.append(
                            dict(
                                arm=arm,
                                site=site,
                                target=target,
                                seed=int(seed),
                                drop=float(-value),
                            )
                        )
    b = effect("DE", "Z_block_error")
    taper = (
        min(b["mean"], b["median"]) >= 0.05
        and b["positive"] >= 7
        and effect("DE", "Z_agent_error")["mean"] >= -0.05
    )
    return dict(
        locality=bool(passes("EW") and passes("EA")),
        over_W=bool(passes("EW")),
        over_A=bool(passes("EA")),
        taper=bool(taper),
        guards={a: {k: bool(v) for k, v in g.items()} for a, g in guards.items()},
        flags=flags,
    )
