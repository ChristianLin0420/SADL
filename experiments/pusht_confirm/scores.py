"""Gate 2A.3 scores with explicit missing values for undefined diagnostics."""

import numpy as np
import torch
from scipy.stats import spearmanr
from experiments.pusht_replication.evaluate import m, fit, RIDGES, GROUPS
from experiments.pusht_locality.supplement import (
    frame_pairs,
    distances,
    commands,
    inverse,
    r2,
    rbf,
)


def correlation(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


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
        assert np.isfinite(scale)
        flat = not np.any(z != z[0])
        result["scores"][site + "_constant"] = int(flat)
        # Only use this divisor to carry out calculations for other metrics.
        # All scale-normalized outputs below are undefined at zero spread.
        if flat:
            scale = 1.0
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
        if flat:
            for name in ("agent", "block"):
                result["scores"][site + "_" + name + "_spread"] = None
            for row in result["routes"]:
                if row["site"] == site:
                    row["spread"] = None
            if site == "Z":
                for field, cols in [
                    ("action", ["response", "latent_error", "latent_hold"]),
                    ("fork", ["differential_sq", "null_sq", "image_effect"]),
                ]:
                    for col in cols:
                        result[field][col] = [None] * len(result[field][col])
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
    result["scores"].update(extra(f, u, bank))
    return result


def extra(train, test, bank):
    y = bank.probes["train"][2]
    v = bank.probes["test"][2]
    a, b = [commands(bank, name) for name in ("train", "test")]
    costs = distances(v)
    i, j = frame_pairs(len(v))
    metrics = {}
    for site, x, z in zip("ZH", train, test):
        d = np.linalg.norm(z[i] - z[j], axis=1)
        for name, cost in costs.items():
            metrics[site + "_rho_" + name] = correlation(d, cost)
        for factor, other in [("agent", "block"), ("block", "agent")]:
            mask = costs[other] <= np.quantile(costs[other], 0.1)
            metrics[site + "_rho_near_" + factor] = correlation(
                d[mask], costs[factor][mask]
            )
        f, g = rbf(x, z)
        score = r2(f, y, g, v)
        for name, sl in GROUPS.items():
            metrics[site + "_rbf_" + name] = float(score[sl].mean())
        for pair, k in [(False, "start"), (True, "pair")]:
            metrics[site + "_inv_" + k] = float(
                r2(inverse(x, pair), a, inverse(z, pair), b, 100.0).mean()
            )
        metrics[site + "_inv_gain"] = (
            metrics[site + "_inv_pair"] - metrics[site + "_inv_start"]
        )
    assert np.isfinite([v for v in metrics.values() if v is not None]).all()
    return metrics
