"""Only the ordinary label-free E arm can be recommended for transfer."""

import numpy as np
from experiments.pusht_locality.rules import METRICS as METRICS, direction as direction
from experiments.pusht_replication.analysis import summarize

CONTRASTS = ["EA", "ML", "EM", "EL", "MA", "LA"]


def delta(t, c, m):
    p = t.pivot(index="seed", columns="arm", values=m)
    assert list(p.index) == list(range(4200, 4210))
    return direction(m) * (p[c[0]] - p[c[1]])


def decide(t, balance):
    def effect(c, m):
        return summarize(delta(t, c, m).values)

    def pusher(c):
        x = effect(c, "Z_agent_error")
        return bool(x["mean"] >= 0.05 and x["positive"] >= 7 and x["lower"] > 0)

    b = effect("EA", "Z_block_error")
    screens = dict(
        pusher=pusher("EA"),
        block=min(b["mean"], b["median"], b["loo_min"]) >= -0.05,
        position=effect("EA", "Z_block")["mean"] >= -0.05,
        orientation=effect("EA", "Z_orientation")["mean"] >= -0.05,
        assignment=effect("EA", "fork_assignment")["mean"] > 0,
        planning=effect("EA", "success")["mean"] >= -0.05,
    )
    flags = []
    for site in "HZ":
        for target in ["agent", "block", "orientation"]:
            for seed, v in delta(t, "EA", site + "_" + target).items():
                if v < -0.1:
                    flags.append(
                        dict(site=site, target=target, seed=int(seed), drop=float(-v))
                    )
    assert len(balance) == 30 and np.isfinite(balance.smd).all()
    matched = bool(balance.smd.abs().max() <= 0.1 and balance.minimum.min() > 0)
    return dict(
        screens={k: bool(v) for k, v in screens.items()},
        transfer=all(screens.values()),
        flags=flags,
        matched=matched,
        locality=matched and pusher("ML"),
    )
