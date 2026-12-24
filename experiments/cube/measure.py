"""Fixed probes, validation-only classifications, then held-out replay."""

import sys
import time
import numpy as np
import torch
import hydra
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from .train import load, owner, verify, ROOT, Images, pixels
from .data import PCTS, SEEDS, ARMS
from .rules import timing, readout, ridge, scores, classify
from experiments.pusht.design import digest, freeze, read
from experiments.pusht_locality.supplement import rbf
from mh_peira_svreg.spectral_probes import effective_rank, jaggedness
from mh_peira_svreg.mh_peira import direct_mh_peira_energy
from collapse_study.regularizers import (
    _canonical_capacity_fraction,
    _relative_excitation_capacity_fraction,
)


def clean(d):
    return {k: float(v) if np.isfinite(v) else None for k, v in d.items()}


def rho(a, b):
    return spearmanr(a, b).statistic if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def match(v):
    y = v["y"]
    x = y[:, 3:]
    dist, ix = cKDTree(x).query(x, k=64)
    q = np.arange(len(x))
    allow = (
        (dist <= 0.01)
        & (ix // 64 != q[:, None] // 64)
        & (np.abs(y[ix, 2] - y[:, None, 2]) >= 0.04)
    )
    i = q[allow.any(1)]
    return i, ix[i, allow[i].argmax(1)]


def effects(v, pred, pairs):
    i, j = pairs
    g = v["y"]
    out = dict(pairs=len(i))
    if len(i):
        dz = g[i, 2] - g[j, 2]
        out.update(
            hand_gap_cm=100 * np.linalg.norm(g[i, 3:] - g[j, 3:], axis=1).mean(),
            cube_gap_cm=100 * np.abs(dz).mean(),
            pair_error=np.linalg.norm(pred[i, 2] - pred[j, 2] - dz)
            / np.linalg.norm(dz),
        )
    m = v["contact"].reshape(-1, 64)
    release = ((np.cumsum(m, axis=1) > 0) & ~m).ravel()
    for label, mask in [
        ("touch", v["contact"]),
        ("released", release),
        ("free", v["free"]),
    ]:
        out[label + "_cm"] = np.abs(pred[mask, 2] - g[mask, 2]).mean() * 100
    return out


def path_quality(v, z):
    vals = []
    for path, y, touch in zip(
        z.reshape(-1, 64, 192), v["y"].reshape(-1, 64, 6), v["contact"].reshape(-1, 64)
    ):
        n = int(np.argmax(touch)) if touch.any() else 64
        if n >= 20 and np.linalg.norm(np.diff(y[:n, 3:], axis=0), axis=1).sum() >= 0.02:
            q = jaggedness(path[:n])
            if np.isfinite(q):
                vals.append(q)
    return dict(jag=np.mean(vals) if vals else np.nan, jag_count=len(vals))


def geometry(z, v):
    rng = np.random.default_rng(77304)
    i = rng.integers(0, len(z), 20000)
    j = (
        (i // 64 + rng.integers(1, len(z) // 64, len(i))) % (len(z) // 64)
    ) * 64 + rng.integers(0, 64, len(i))
    d = np.linalg.norm(z[i] - z[j], axis=1)
    y = v["y"][i] - v["y"][j]
    return dict(
        rho=rho(d, np.linalg.norm(y, axis=1)),
        cube_rho=rho(d, np.linalg.norm(y[:, :3], axis=1)),
        arm_rho=rho(d, np.linalg.norm(y[:, 3:], axis=1)),
    )


class Probe:
    def __init__(self, split):
        self.rgb = Images()
        self.f, self.v = [dict(np.load(ROOT / (k + ".npz"))) for k in ["fit", split]]
        # Keep the exact same input pixels across checkpoints.
        self.images = {
            k: torch.cat(
                [
                    torch.as_tensor(self.rgb(ix), device="cuda")
                    for ix in np.array_split(val["idx"], 64)
                ]
            )
            for k, val in [("fit", self.f), ("eval", self.v)]
        }
        eps = self.v["idx"][::64] // 201
        self.clips = self.rgb(eps[:, None] * 201 + 80 + np.arange(0, 40, 5))
        self.pairs = match(self.v)
        self.routes = {
            k: dict(np.load(ROOT / (k + "_routes.npz"))) for k in ("cube", "arm")
        }
        self.split = split

    @torch.no_grad()
    def features(self, net, im):
        result = []
        for i in range(0, len(im), 512):
            y = net.encode({"pixels": pixels(im[i : i + 512])[:, None]})
            result.append(torch.stack([y["emb"][:, 0], y["h_cls"][:, 0]]).cpu().numpy())
        return np.concatenate(result, axis=1).astype(float)

    def mode(self, net):
        z, h = [
            torch.from_numpy(x).reshape(-1, 8, 192).float()
            for x in self.features(net, self.clips)
        ]
        return dict(
            energy=float(direct_mh_peira_energy(z, horizons=(1,))),
            excitation=float(
                _relative_excitation_capacity_fraction(h, snr=9.0, eps=1e-8)[0]
            ),
            transmission=float(
                _canonical_capacity_fraction(
                    h, z.transpose(0, 1), ridge=0.001, snr=9.0, eps=1e-8
                )[0]
            ),
        )

    def score(self, net, path, pct):
        f, v = self.f, self.v
        xall, zall = (
            self.features(net, self.images["fit"]),
            self.features(net, self.images["eval"]),
        )
        row = {}
        final = pct == 100 and self.split == "test"
        if self.split == "test":
            row.update(self.mode(net))
        if final:
            route = {
                k: self.features(net, data["images"].reshape(-1, 224, 224, 3)).reshape(
                    2, 24, 41, 192
                )
                for k, data in self.routes.items()
            }
            summary = []
            errors = []
        for n, site in enumerate(["Z", "H"]):
            x, z = xall[n], zall[n]
            metrics, w, pred = readout(x, z, f, v)
            metrics.update(rank=effective_rank(z))
            if site == "Z":
                metrics.update(timing(x, z, f, v))
            if final:
                metrics.update(
                    geometry(z, v), **effects(v, pred, self.pairs), **path_quality(v, z)
                )
                for alt in (0.001, 1.0, 100.0):
                    st = readout(x, z, f, v, alt)[0]
                    summary.append(dict(site=site, ridge=alt, **clean(st)))
                xx, zz = rbf(x, z)
                out = readout(xx, zz, f, v)[0]
                metrics.update({"rbf_" + k: t for k, t in out.items()})
                for method, a, b in [
                    ("arm_only", f["controls"], v["controls"]),
                    ("both", np.c_[f["controls"], x], np.c_[v["controls"], z]),
                ]:
                    p = ridge(a, f["y"][:, :3], b)[0]
                    rr = scores(v["y"][:, :3], p)
                    metrics[method] = rr.mean()
                    metrics[method + "_height"] = rr[2]
                metrics.update(
                    incremental=metrics["both"] - metrics["arm_only"],
                    inc_height=metrics["both_height"] - metrics["arm_only_height"],
                )
                for k, sl in [("cube", slice(0, 2)), ("arm", slice(3, 6))]:
                    values = []
                    for num, (u, pos) in enumerate(
                        zip(route[k][n], self.routes[k]["states"])
                    ):
                        true = pos[:, sl] - pos[:1, sl]
                        err = np.linalg.norm(
                            (u - u[0]) @ w[:, sl] - true
                        ) / np.linalg.norm(true)
                        values.append(err)
                        errors.append(
                            dict(
                                site=site,
                                factor=k,
                                scene=num,
                                error=float(err),
                                distinct=len(np.unique(u, axis=0)),
                            )
                        )
                    metrics[k + "_error"] = np.mean(values)
                cov = np.cov(z, rowvar=False)
                ev, vec = np.linalg.eigh(cov)
                sel = np.arange(0, len(z), 13)
                np.savez(
                    path / (site + "_pca.npz"),
                    values=ev[::-1],
                    coord=(z[sel] - z.mean(0)) @ vec[:, ::-1][:, :3],
                    y=v["y"][sel],
                    contact=v["contact"][sel],
                    idx=v["idx"][sel],
                )
            row.update({site + "_" + k: t for k, t in metrics.items()})
        result = dict(scores=clean(row))
        if final:
            result.update(routes=errors, ridges=summary)
        return result


def collect():
    finals = {}
    cfg = read(ROOT / "freeze.json")
    for p, sha in cfg["files"].items():
        assert digest(p) == sha, p
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{seed}_{arm}"
            d = ROOT / key
            r = read(d / "complete.json")
            assert r["receipt"]["physical_gpu"] == owner(seed)
            assert (
                digest(d / "last.pt") == r["last"]
                and digest(d / "logs.json") == r["logs"]
            )
            assert read(d / "contract.json")["manifest"] == digest(ROOT / "freeze.json")
            if arm == "L":
                assert read(d / "fork.json")["parent"] == digest(
                    ROOT / f"{seed}_A/parent.pt"
                )
            assert set(r["snap"]) == {str(p) for p in PCTS if arm != "L" or p > 50}
            for pct, entry in r["snap"].items():
                assert digest(d / f"p{pct}.pt") == entry["sha"]
            finals[key] = r
    freeze(ROOT / "finals.json", finals)
    print("Verified all 48 runs")


def cohorts():
    rows = {}
    for s in SEEDS:
        for a in ARMS:
            k = f"{s}_{a}"
            curve = read(ROOT / k / "val.json")
            assert list(sorted(map(int, curve))) == PCTS
            h, g = [
                [curve[str(p)]["scores"][m] for p in PCTS]
                for m in ["Z_height", "Z_arm"]
            ]
            rows[k] = classify(h, g)
    freeze(ROOT / "cohorts.json", rows)
    print("Frozen validation cohorts", len(rows))


def run(split, device, dev=False):
    verify(device)
    torch.use_deterministic_algorithms(True)
    if not dev:
        assert (ROOT / "finals.json").exists()
        if split == "test":
            assert (ROOT / "cohorts.json").exists()
    b = Probe(split if not dev else "val")
    if dev:
        b.split = "test"
    for seed in [4299] if dev else SEEDS:
        if owner(seed) != device:
            continue
        for arm in "A" if dev else ARMS:
            d = ROOT / f"{seed}_{arm}"
            file = d / (split + ".json")
            if file.exists():
                continue
            net = (
                hydra.utils.instantiate(read(d / "contract.json")["config"])
                .cuda()
                .eval()
            )
            grid = [100] if dev else PCTS
            curve = {}
            for pct in grid:
                if arm == "L" and pct <= 50:
                    curve[str(pct)] = read(ROOT / f"{seed}_A" / (split + ".json"))[
                        str(pct)
                    ]
                    continue
                p = d / f"p{pct}.pt"
                if not dev:
                    assert (
                        digest(p) == read(d / "complete.json")["snap"][str(pct)]["sha"]
                    )
                net.load_state_dict(load(p))
                curve[str(pct)] = b.score(net, d, pct)
            freeze(file, curve)
            print(time.ctime(), d.name, split, "done", flush=True)
            del net


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "collect":
        collect()
    elif arg == "cohorts":
        cohorts()
    else:
        assert arg in ("val", "test", "probe_dev")
        run(arg, int(sys.argv[2]), arg == "probe_dev")
