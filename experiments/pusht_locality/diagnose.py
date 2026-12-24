"""Analyze existing models on validation and controlled development scenes."""

from unittest.mock import patch
import numpy as np
import pandas as pd
from experiments.pusht_replication import evaluate as base
from experiments.pusht_extension import stimuli
from experiments.pusht.design import read, freeze, digest
from experiments.pusht.run import gpu, Bank

OLD = base.OUT
OUT = OLD.parent / "gate2al"
OUT.mkdir(exist_ok=True)
ARMS = "AESCWD"
SEEDS = base.SEEDS
KEYS = [f"{s}_{a}" for s in SEEDS for a in ARMS]


def paths(factor, dev):
    for path in stimuli.poses(factor):
        p = path.copy()
        axis = np.flatnonzero(np.ptp(p, axis=0))[0] % 2
        fixed = 1 - axis
        moving = fixed + (2 if factor == "block" else 0)
        p[:, moving] += (-7 if dev else 5) * (1 if p[0, moving] < 256 else -1)
        p[:, axis + (2 if factor == "agent" else 0)] += -17 if dev else 21
        yield p


def scenes(dev=False):
    targets = {}
    for k in ("agent", "block"):
        targets[k] = list(paths(k, dev))
        from experiments.pusht_replication.design import new_poses

        allpaths = (
            targets[k]
            + list(paths(k, not dev))
            + list(stimuli.poses(k))
            + list(new_poses(k))
        )
        assert len({p.tobytes() for p in allpaths}) == 96
    with patch.object(stimuli, "poses", lambda k: targets[k]):
        return stimuli.scenes()


def controlled(net, grid):
    return {
        k: np.stack([base.m.features(net, im) for im in np.split(images, 24)], axis=1)
        for k, (images, _) in grid.items()
    }


def diagnose():
    receipt = gpu()
    records = read(OLD / "finals.json")
    assert len(records) == 50
    for key, record in records.items():
        for k, file in [
            ("curve", "curve.json"),
            ("sha", "last.pt"),
            ("weights", "exports/pusht/weights_epoch_1.pt"),
        ]:
            assert digest(OLD / key / file) == record[k]
    bank = Bank()
    grid = scenes(True)
    _, train, y = bank.probes["train"]
    eps, val, v = bank.probes["val"]
    rows = []
    for key in KEYS:
        if key[-1] not in "AEC":
            continue
        net = base.model(key, records[key])
        script = controlled(net, grid)
        for i, (site, x, z) in enumerate(
            zip("ZH", base.m.features(net, train), base.m.features(net, val))
        ):
            for r in base.RIDGES:
                w = base.fit(x, y, r)
                err = ((z - x.mean(0)) @ w + y.mean(0) - v) ** 2
                for group, sl in base.GROUPS.items():
                    score = (
                        1
                        - (
                            err[:, sl].sum(0)
                            / ((v[:, sl] - v[:, sl].mean(0)) ** 2).sum(0)
                        ).mean()
                    )
                    sse = err[:, sl].reshape(-1, 8, 2).sum((1, 2))
                    row = dict(
                        seed=int(key[:4]),
                        arm=key[-1],
                        site=site,
                        target=group,
                        ridge=r,
                        r2=score,
                        worst=int(eps[sse.argmax()]),
                        share=sse.max() / sse.sum(),
                    )
                    if group != "orientation":
                        vals = [
                            base.m.route(u, p, w, base.m.norm(z.std(0)), sl)[
                                "relative_error"
                            ]
                            for u, p in zip(script[group][i], grid[group][1])
                        ]
                        row.update(
                            error=np.mean(vals),
                            median=np.median(vals),
                            p90=np.quantile(vals, 0.9),
                        )
                    rows.append(row)
        print("validated", key, flush=True)
        del net
    pd.DataFrame(rows).to_csv(OUT / "validation.csv", index=False)
    freeze(
        OUT / "diagnostic.json",
        dict(
            gpu=receipt,
            verified=len(records),
            old=digest(OLD / "finals.json"),
            validation=digest(OUT / "validation.csv"),
        ),
    )


if __name__ == "__main__":
    diagnose()
