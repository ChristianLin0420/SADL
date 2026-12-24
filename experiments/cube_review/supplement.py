"""Report PR curves and route smoothness on the same fixed endpoints."""

import sys
import numpy as np
import hydra
import torch
from sklearn.metrics import precision_recall_curve
from experiments.cube.measure import (
    Probe,
    verify,
    SEEDS,
    ARMS,
    ROOT,
    owner,
    digest,
    read,
    load,
    readout,
    freeze,
)
from mh_peira_svreg.spectral_probes import jaggedness


def main(device):
    verify(device)
    torch.use_deterministic_algorithms(True)
    b = Probe("test")
    finals = read(ROOT / "finals.json")
    for s in SEEDS:
        if owner(s) != device:
            continue
        for a in ARMS:
            k = f"{s}_{a}"
            path = ROOT / k
            file = path / "supplement.json"
            if file.exists():
                continue
            assert digest(path / "p100.pt") == finals[k]["snap"]["100"]["sha"]
            ref = read(path / "test.json")["100"]["scores"]
            net = (
                hydra.utils.instantiate(read(path / "contract.json")["config"])
                .cuda()
                .eval()
            )
            net.load_state_dict(load(path / "p100.pt"))
            x, z = [b.features(net, b.images[j]) for j in ("fit", "eval")]
            curves = []
            routes = []
            for i, site in enumerate("ZH"):
                metrics, _, pred = readout(x[i], z[i], b.f, b.v)
                for name, val in metrics.items():
                    np.testing.assert_allclose(val, ref[site + "_" + name], atol=1e-6)
                p, r, _ = precision_recall_curve(b.v["contact"], pred[:, 6])
                for q in np.linspace(0, 1, 201):
                    j = min(len(p) - 1, np.searchsorted(-r, -q))
                    curves.append(dict(site=site, recall=q, precision=float(p[j])))
            for factor, data in b.routes.items():
                u = b.features(net, data["images"].reshape(-1, 224, 224, 3)).reshape(
                    2, 24, 41, 192
                )
                for site, bank in zip("ZH", u):
                    for j, pathz in enumerate(bank):
                        xj = jaggedness(pathz)
                        routes.append(
                            dict(
                                site=site,
                                scene=j,
                                factor=factor,
                                jag=float(xj) if np.isfinite(xj) else None,
                            )
                        )
            freeze(file, dict(pr=curves, routes=routes))
            del net
            print("checked", k, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
