"""Freeze two full response planes on the fitting fold. Check them out of fold."""

import numpy as np
from scipy.special import expit
from mh_peira_svreg.adaptive import fit_switch, features
from mh_peira_svreg.dynamic import Stratum, solve, audit, certified
from experiments.cpa_pusht.train import history, projection, masks


def planes(z, u):
    mu, q = projection(z)
    par = fit_switch(z - mu, u, q.T)
    v = q @ par["q"].T
    inc = q @ par["reg"][-4:-2].T
    f, d, _ = np.linalg.svd(inc - v @ (v.T @ inc), full_matrices=False)
    sv = np.linalg.svd(par["reg"][-2:], compute_uv=False)
    assert np.linalg.norm(f.T @ v) < 1.0e-6
    return mu, q, par, f, v, float(min(sv[-1], d[-1]))


def prob(z, mu, q, par):
    x = (z[:, 2:-1] - mu) @ q
    return expit(features(x) @ par["b"]).ravel()


def groups(z, u, mu, q, par, f, v, low, median):
    h = history(u).reshape(-1, 4)
    hist = np.linalg.solve(low, h.T).T
    p = prob(z, mu, q, par)
    x = z[:, 2:-1].reshape(-1, z.shape[2]).astype(float)
    y = z[:, 3:].reshape(-1, z.shape[2]).astype(float)
    out = []
    counts = []
    condition = []
    for ix in [np.ones(len(p), bool), p <= median, p > median]:
        if ix.sum() < 32:
            raise ArithmeticError("fewer than 32 history pairs")
        j, l = [a[ix].T @ hist[ix] / ix.sum() for a in (x, y)]
        out.append(Stratum(f.T @ j, f.T @ l, v.T @ j, v.T @ l))
        counts.append(int(ix.sum()))
        condition.append(float(np.linalg.cond(hist[ix].T @ hist[ix])))
    return out, counts, condition


def design(z, u):
    train = slice(0, 512)
    val = slice(512, 768)
    assert len(z) == len(u) == 768
    mu, q, par, f, v, rank = planes(z[train], u[train])
    _, _, valpar, ff, vv, vrank = planes(z[val], u[val])
    overlaps = np.array(
        [np.linalg.svd(a.T @ b, compute_uv=False) for a, b in [(f, ff), (v, vv)]]
    )
    h = history(u[train]).reshape(-1, 4)
    low = np.linalg.cholesky(h.T @ h / len(h))
    median = float(np.median(prob(z[train], mu, q, par)))
    fit, n, d = groups(z[train], u[train], mu, q, par, f, v, low, median)
    chk, m, e = groups(z[val], u[val], mu, q, par, f, v, low, median)
    support = dict(
        smallest_singular=min(rank, vrank),
        mass=[float(par["mass"]), float(valpar["mass"])],
        aligned_cosines=overlaps.tolist(),
        count=[n, m],
        condition=[d, e],
        median=median,
    )
    support["ok"] = bool(
        min(rank, vrank) > 1.0e-8
        and overlaps.min() > 0.05
        and max(d + e) < 1.0e6
        and min(n + m) >= 32
    )
    return fit, chk, support


def evaluate(m, fit, check, support):
    a = audit(fit, m)
    b = audit(check, m)
    return dict(
        fit=a,
        check=b,
        supported=bool(support["ok"]),
        certified=bool(support["ok"] and certified(a) and certified(b)),
    )


def choose(z, u, prior=None, include_old=True):
    try:
        fit, chk, support = design(z, u)
    except (ArithmeticError, np.linalg.LinAlgError) as e:
        return dict(support=dict(ok=False, reason=str(e)), methods={}), {}
    prior = prior or {}
    out = dict(support=support, methods={})
    raw = {}
    if include_old:
        try:
            old = masks(z[:512], u[:512])["CPA"][0]
        except RuntimeError as exc:
            from .legacy import cpa_only

            out["legacy_error"] = str(exc)
            old = cpa_only(z[:512], u[:512])
        raw["refresh"] = old
        out["methods"]["refresh"] = dict(
            M=old.tolist(), **evaluate(old, fit, chk, support)
        )
    for key in ["dynamic", "spectral"]:
        last = prior.get(key)
        if last is not None and evaluate(last, fit, chk, support)["certified"]:
            m = last
            solution = {"status": "retained"}
        else:
            m, solution = solve(fit, spectral=key == "spectral", prior=last)
        out["methods"][key] = dict(
            M=m.tolist(), solution=solution, **evaluate(m, fit, chk, support)
        )
        raw[key] = m
    # Global-only solutions are diagnostic only and never enter candidate selection.
    g, info = solve(fit[:1])
    out["global_only"] = dict(
        M=g.tolist(), solution=info, **evaluate(g, fit[:1], chk[:1], support)
    )
    out["distance"] = float(np.linalg.norm(raw["dynamic"] - raw["spectral"]))
    return out, raw
