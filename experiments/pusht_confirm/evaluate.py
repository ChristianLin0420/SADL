"""Open the common test set only after all endpoints and comparisons freeze."""

import hashlib
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
from experiments.pusht.run import Bank, gpu
from experiments.pusht_extension import stimuli
from experiments.pusht_replication import evaluate as base
from .scores import score as measure
from .design import OUT, KEYS, read, digest, freeze, grid as scenes, sources


def starts(bank):
    eps = bank.probes["test"][0]
    assert len(eps) == len(set(eps)) == 148
    return bank.offset[eps] + (bank.lengths[eps] - 40) // 2


def add_test(bank, part):
    eps = np.array(part["clips"])
    assert not set(eps) & (set(part["excluded"]) | {e for e, _ in part["planning"]})
    assert set(eps) <= set(bank.ids["test"])
    bank.probes["test"] = (eps, None, None)
    pos = starts(bank)

    def fetch(k):
        return np.concatenate([bank.file[k][i : i + 40 : 5] for i in pos])

    u = fetch("state").astype(float)
    v = np.c_[u[:, :4], np.sin(u[:, 4]), np.cos(u[:, 4])]
    bank.probes["test"] = (eps, fetch("pixels"), v)


def main():
    from .dispatch import dispatch
    from .device import owner

    gpu()
    finals = {}
    for device in [0, 1]:
        records = read(OUT / f"gpu{device}.json")
        assert set(records) == {k for k in KEYS if owner(int(k[:4])) == device}
        finals.update(records)
    freeze(OUT / "finals.json", finals)
    config = read(OUT / "freeze.json")
    assert sources() == config["sources"]
    for k in ["partition", "ridges"]:
        assert config[k] == digest(OUT / (k + ".json"))
    part = read(OUT / "partition.json")
    assert part["planner"] == digest(OUT / "planner_split.json")
    assert part["poses"] == digest(OUT / "poses.json")
    assert part["planning"] == read(OUT / "data.json")["test"]
    finals = read(OUT / "finals.json")
    assert set(finals) == set(KEYS)
    for key, r in finals.items():
        for k, f in [
            ("weights", "exports/pusht/weights_epoch_1.pt"),
            ("curve", "curve.json"),
            ("sha", "last.pt"),
        ]:
            assert digest(OUT / key / f) == r[k]
    files = [
        Path(__file__).with_name(k + ".py")
        for k in [
            "evaluate",
            "scores",
            "locked",
            "device",
            "dispatch",
            "parallel",
            "planner",
            "protocol",
            "resume",
            "balance",
            "robustness",
            "analysis",
            "rules",
        ]
    ]
    files.extend(
        Path("experiments/pusht_locality/" + k + ".py")
        for k in ["evaluate", "supplement", "rules"]
    )
    files.extend(
        [Path(base.cem.__file__), Path("experiments/pusht_replication/analysis.py")]
    )
    freeze(
        OUT / "eval_freeze.json",
        dict(
            inputs=digest(OUT / "finals.json"),
            train=digest(OUT / "freeze.json"),
            source={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files},
        ),
    )
    with (
        patch.object(base, "OUT", OUT),
        patch.object(stimuli, "starts", starts),
        patch.object(base.m, "starts", starts),
    ):
        if not (OUT / "measurements.json").exists():
            bank = Bank()
            choice = read(OUT / "ridges.json")["chosen"]
            add_test(bank, part)
            grid = scenes()
            assert {
                k: hashlib.sha256(x[0].tobytes()).hexdigest() for k, x in grid.items()
            } == part["grid"]
            fork = base.forks(bank)
            for key in KEYS:
                p = OUT / key / "metrics.json"
                if not p.exists():
                    net = base.model(key, finals[key])
                    freeze(p, measure(net, bank, grid, fork, choice))
                    del net
                print("measured", key, flush=True)
            freeze(
                OUT / "measurements.json",
                {k: digest(OUT / k / "metrics.json") for k in KEYS},
            )
            del bank
            torch.cuda.empty_cache()
    dispatch()


if __name__ == "__main__":
    main()
