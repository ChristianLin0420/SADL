"""Replay the registered endpoint measurements on held-out trajectories."""

import sys
import numpy as np
import torch, hydra
from experiments.cube.measure import Probe, load, verify, read, freeze, digest, owner
from mh_peira_svreg.spectral_probes import jaggedness
from .match import ROOT, SEEDS, OLD


def summary():
    result = {}
    for s in SEEDS:
        for a in "LC":
            k = f"{s}_{a}"
            path = ROOT / k
            d = read(path / "complete.json")
            for f, key in [
                ("p100.pt", "weights"),
                ("logs.json", "logs"),
                ("fork.json", "fork"),
            ]:
                assert digest(path / f) == d[key]
            assert d["receipt"]["physical_gpu"] == owner(s)
            assert d["design"] == digest(ROOT / "design.json")
            assert read(path / "fork.json") == read(OLD / f"{s}_L/fork.json")
            result[k] = d
    freeze(ROOT / "finals.json", result)


def main(device):
    verify(device)
    torch.use_deterministic_algorithms(True)
    b = Probe("test")
    finals = read(ROOT / "finals.json")
    for k, ref in finals.items():
        if owner(int(k[:4])) != device:
            continue
        path = ROOT / k
        if (path / "test.json").exists():
            continue
        assert ref["weights"] == digest(path / "p100.pt")
        net = (
            hydra.utils.instantiate(read(path / "contract.json")["config"])
            .cuda()
            .eval()
        )
        net.load_state_dict(load(path / "p100.pt"))
        v = b.score(net, path, 100)
        for factor, r in b.routes.items():
            bank = b.features(net, r["images"].reshape(-1, 224, 224, 3)).reshape(
                2, 24, 41, 192
            )
            for i, site in enumerate("ZH"):
                for row in v["routes"]:
                    if row["factor"] == factor and row["site"] == site:
                        x = jaggedness(bank[i, row["scene"]])
                        row["jag"] = float(x) if np.isfinite(x) else None
        freeze(path / "test.json", v)
        print("measured", k, flush=True)
        del net


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        summary()
    else:
        main(int(sys.argv[1]))
