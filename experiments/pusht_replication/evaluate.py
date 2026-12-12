"""Select shared readouts on validation, then unseal a fresh test bank."""

import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from experiments.pusht.run import gpu, Bank
from experiments.pusht_extension import measure as m
from experiments.pusht_extension.stimuli import forks, starts
from experiments.pusht.data import DATA
from experiments.pusht.design import validate_rows
from tools import gate2a_cadence as cem
from .design import (
    OUT,
    ROOT,
    SEEDS,
    ARMS,
    RIDGES,
    read,
    digest,
    freeze,
    sources,
    scenes,
)

GROUPS = {"agent": slice(0, 2), "block": slice(2, 4), "orientation": slice(4, 6)}
KEYS = [f"{s}_{a}" for s in SEEDS for a in ARMS]


def model(key, record):
    folder = OUT / key
    path = folder / "exports/pusht/weights_epoch_1.pt"
    assert (
        digest(path) == record["weights"]
        and digest(folder / "last.pt") == record["sha"]
    )
    net, _ = m.pilot_model(m.pilot_cell(int(key.split("_")[0]), 256), 10)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.cuda().eval()


def fit(x, y, reg):
    scale = x.std(0).clip(1e-8)
    t = (x - x.mean(0)) / scale
    return (
        np.linalg.solve(t.T @ t + reg * np.eye(x.shape[1]), t.T @ (y - y.mean(0)))
        / scale[:, None]
    )


def select(scores):
    chosen = {}
    for group in next(iter(scores.values())):
        avg = np.mean([row[group] for row in scores.values()], axis=0)
        if not np.isfinite(avg).all():
            raise ValueError("nonfinite validation measure")
        chosen[group] = min(zip(avg, [-r for r in RIDGES]))[1] * -1
    return chosen


def validation(bank, finals):
    _, train, y = bank.probes["train"]
    _, valid, v = bank.probes["val"]
    scores = {}
    for key in KEYS:
        path = OUT / key / "readout_val.json"
        if not path.exists():
            net = model(key, finals[key])
            f = m.features(net, train)
            u = m.features(net, valid)
            row = {}
            for site, x, test in zip("ZH", f, u):
                err = []
                for r in RIDGES:
                    pred = (test - x.mean(0)) @ fit(x, y, r) + y.mean(0)
                    err.append((((pred - v) / y.std(0)) ** 2).mean(0))
                for group, sl in GROUPS.items():
                    row[site + "_" + group] = np.array(err)[:, sl].mean(1).tolist()
            freeze(path, row)
            del net
        scores[key] = read(path)
        print("validation", key, flush=True)
    record = dict(
        chosen=select(scores),
        scores=scores,
        finals=digest(OUT / "finals.json"),
        candidates=RIDGES,
    )
    freeze(OUT / "ridges.json", record)
    print("sealed ridge", record["chosen"], flush=True)
    return record["chosen"]


def add_test(bank, partition):
    assert (OUT / "ridges.json").exists()
    eps = np.array(partition["clips"])
    assert len(set(eps)) == 512 and not set(eps) & (
        set(partition["excluded"]) | {e for e, _ in partition["planning"]}
    )
    pos = bank.offset[eps] + (bank.lengths[eps] - 40) // 2

    def fetch(k):
        return np.concatenate([bank.file[k][i : i + 40 : 5] for i in pos])

    states = fetch("state").astype(float)
    y = np.column_stack((states[:, :4], np.sin(states[:, 4]), np.cos(states[:, 4])))
    bank.probes["test"] = (eps, fetch("pixels"), y)
    np.testing.assert_array_equal(pos, starts(bank))


def score(net, bank, grid, fork, choice):
    _, train, y = bank.probes["train"]
    _, test, v = bank.probes["test"]
    f = m.features(net, train)
    u = m.features(net, test)
    script = {
        k: np.stack([m.features(net, im) for im in np.split(images, 24)], axis=1)
        for k, (images, _) in grid.items()
    }
    result = {"routes": [], "sensitivity": [], "scores": {}}
    for i, site in enumerate("ZH"):
        x, z = f[i], u[i]
        scale = m.norm(z.std(0))
        assert scale > 0
        result["scores"][site + "_rank"] = m.effective_rank(z)
        weights = {}
        for r in RIDGES:
            w = fit(x, y, r)
            weights[r] = w
            pred = (z - x.mean(0)) @ w + y.mean(0)
            err = (pred - v) ** 2
            r2 = 1 - err.sum(0) / ((v - v.mean(0)) ** 2).sum(0)
            for group, sl in GROUPS.items():
                name = site + "_" + group
                selected = r == choice[name]
                score = float(r2[sl].mean())
                record = dict(
                    site=site, group=group, ridge=r, selected=selected, r2=score
                )
                if selected:
                    result["scores"][name] = score
                if group != "orientation":
                    routes = [
                        m.route(zz, path, w, scale, sl)
                        for zz, path in zip(script[group][i], grid[group][1])
                    ]
                    record["error"] = float(
                        np.mean([rr["relative_error"] for rr in routes])
                    )
                    if selected:
                        result["routes"].extend(
                            dict(site=site, factor=group, scene=j, **rr)
                            for j, rr in enumerate(routes)
                        )
                        result["scores"][name + "_error"] = record["error"]
                        result["scores"][name + "_flat"] = sum(
                            rr["constant"] for rr in routes
                        )
                        result["scores"][name + "_spread"] = float(
                            np.mean([rr["spread"] for rr in routes])
                        )
                        jags = [rr["jag"] for rr in routes if rr["jag"] is not None]
                        result["scores"][name + "_jag"] = (
                            float(np.mean(jags)) if jags else None
                        )
                result["sensitivity"].append(record)
        if site == "Z":
            result.update(
                m.actions(net, bank, z, weights[choice["Z_agent"]], scale, fork)
            )
    z, h = [torch.from_numpy(t).reshape(-1, 8, 192) for t in u]
    result["scores"].update(
        energy=float(m.direct_mh_peira_energy(z, horizons=(1,))),
        excitation=float(
            m._relative_excitation_capacity_fraction(h, snr=9.0, eps=1e-8)[0]
        ),
        transmission=float(
            m._canonical_capacity_fraction(
                h, z.transpose(0, 1), ridge=0.001, snr=9.0, eps=1e-8
            )[0]
        ),
    )
    return result


def planning(key):
    old = ROOT / "3072_A/cem_seed42"
    folder = OUT / key
    here = folder / "cem_seed42"
    for name, path in [
        ("cache/datasets/" + DATA.name, DATA),
        ("cache/checkpoints/model", folder / "exports/pusht"),
        ("spec.json", old / "spec.json"),
    ]:
        link = here / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(path)
        assert link.resolve(strict=True) == path.resolve(strict=True)
    target = here / "hydra/.hydra/overrides.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    args = (
        (old / "hydra/.hydra/overrides.yaml")
        .read_text()
        .replace(str(old), str(here))
        .replace(str(ROOT / "episodes.json"), str(OUT / "planner_split.json"))
    )
    assert str(OUT / "planner_split.json") in args
    if not target.exists():
        target.write_text(args)
    assert target.read_text() == args
    with patch.object(cem, "ROOT", OUT):
        result = cem.replay(key)
    validate_rows(result["rows"], read(OUT / "partition.json")["planning"])
    freeze(folder / "planning.json", result)


def main():
    gpu()
    contract = read(OUT / "freeze.json")
    partition = read(OUT / "partition.json")
    assert contract["sources"] == sources() and contract["partition"] == digest(
        OUT / "partition.json"
    )
    assert digest(OUT / "planner_split.json") == partition["planner"]
    finals = read(OUT / "finals.json")
    assert set(finals) == set(KEYS)
    freeze(
        OUT / "eval_freeze.json",
        dict(
            inputs=digest(OUT / "finals.json"),
            source={
                str(p): digest(p)
                for p in (
                    Path(__file__),
                    Path(m.__file__),
                    Path(cem.__file__),
                    Path(__file__).with_name("analysis.py"),
                )
            },
        ),
    )
    if not (OUT / "measurements.json").exists():
        bank = Bank()
        choice = validation(bank, finals)
        add_test(bank, partition)
        grid = scenes()
        assert {
            k: hashlib.sha256(x[0].tobytes()).hexdigest() for k, x in grid.items()
        } == partition["grid"]
        fork = forks(bank)
        for key in KEYS:
            path = OUT / key / "metrics.json"
            if not path.exists():
                net = model(key, finals[key])
                result = score(net, bank, grid, fork, choice)
                freeze(path, result)
                del net
            print("measured", key, flush=True)
        freeze(
            OUT / "measurements.json",
            {key: digest(OUT / key / "metrics.json") for key in KEYS},
        )
        del bank
        torch.cuda.empty_cache()
    for key in KEYS:
        planning(key)
    freeze(
        OUT / "plans.json", {key: digest(OUT / key / "planning.json") for key in KEYS}
    )


if __name__ == "__main__":
    main()
