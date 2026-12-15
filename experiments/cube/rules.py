"""Frozen scoring rules for the paired Cube experiment."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from .data import PCTS, SEEDS


def ridge(x, y, z, reg=1.0):
    mean = x.mean(0)
    scale = x.std(0).clip(1e-8)
    a = (x - mean) / scale
    w = (
        np.linalg.solve(a.T @ a + reg * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
        / scale[:, None]
    )
    return (z - mean) @ w + y.mean(0), w


def scores(y, p):
    denom = np.square(y - y.mean(0)).sum(0)
    return 1 - np.square(p - y).sum(0) / np.where(denom > 1e-12, denom, np.nan)


def readout(x, z, f, v, penalty=1.0):
    y = f["y"]
    pred, w = ridge(x, np.c_[y, f["contact"]], z, penalty)
    r = scores(v["y"], pred[:, :6])
    mask = v["free"]
    free = scores(v["y"][mask, :2], pred[mask, :2])
    return (
        dict(
            height=r[2],
            arm=r[3:6].mean(),
            free=free.mean(),
            free_x=free[0],
            free_y=free[1],
            xy=r[:2].mean(),
            contact=roc_auc_score(v["contact"], pred[:, 6]),
            pr=average_precision_score(v["contact"], pred[:, 6]),
            height_cm=100 * np.abs(pred[:, 2] - v["y"][:, 2]).mean(),
        ),
        w,
        pred,
    )


def classify(h, g):
    h = np.array(h) >= 0.7
    g = np.array(g) >= 0.7
    assert len(h) == len(PCTS) == len(g)
    mid = PCTS.index(50)
    acq = lost = back = after = None
    why = "indeterminate"
    for i, p in enumerate(PCTS):
        if not i:
            continue
        ok = h[i - 1 : i + 1].all()
        good = g[i - 1 : i + 1].all()
        low = not h[i - 1 : i + 1].any()
        if ok and acq is None:
            acq = p
        if acq is not None and low and good and lost is None:
            lost = p
        if lost is not None and ok and good and back is None:
            back = p
        if i == mid:
            if low and good:
                why = "missed" if acq is None else "lost"
            elif low and not g[i - 1 : i + 1].any():
                why = "broad"
            elif ok and good:
                why = "retained"
        if i > mid + 1 and ok and good and after is None:
            after = p
    retained = bool(h[-2:].all() and g[-2:].all())
    return dict(
        initial=bool(h[0]),
        mid=why,
        acquired=acq,
        lost=lost,
        recovered=back,
        post=after,
        retained=retained,
        post_sustained=bool(after is not None and retained),
    )


def integral(values):
    n = PCTS.index(50) + 1
    p = np.array(PCTS[:n])
    return np.trapezoid(np.asarray(values)[:n], x=p) / 50


def paired(v):
    x = np.asarray(v)
    assert x.shape == (len(SEEDS),) and np.isfinite(x).all()
    idx = np.random.default_rng(24681).integers(0, len(x), (10000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        positive=int((x > 0).sum()),
        lower=float(lo),
        upper=float(hi),
    )


def decision(delta):
    early = paired(delta["early"])
    return dict(
        acquisition=early["mean"] >= 0.05
        and early["positive"] >= 8
        and early["lower"] > 0,
        arm=bool(np.mean(delta["arm"]) >= -0.05),
        free=bool(np.mean(delta["free"]) >= -0.05),
        motion=bool(np.mean(delta["cube_error"]) <= 0.05),
        corroboration=bool(
            np.mean(delta["incremental"]) > 0 or np.mean(delta["contact"]) > 0
        ),
    )


def timing(x, z, f, v):
    """Partial height readout after removing each time bin's training mean."""

    def residual(a, b):
        mu = a.reshape(-1, 64, a.shape[1]).mean(0)
        return tuple(
            (u.reshape(-1, 64, a.shape[1]) - mu).reshape(u.shape) for u in [a, b]
        )

    y, t = residual(f["y"][:, 2:3], v["y"][:, 2:3])
    a, b = residual(x, z)
    c, d = residual(f["controls"], v["controls"])
    base = np.square(t).sum()

    def gain(first, second):
        pred = ridge(first, y, second)[0]
        return 1 - np.square(pred - t).sum() / base

    total = np.square(v["y"][:, 2] - v["y"][:, 2].mean()).sum()
    clock = np.tile(f["contact"].reshape(-1, 64).mean(0), len(t) // 64)
    return dict(
        time_height=1 - base / total,
        time_contact=roc_auc_score(v["contact"], clock),
        residual=gain(a, b),
        time_arm=gain(c, d),
        beyond_arm=gain(np.c_[c, a], np.c_[d, b]) - gain(c, d),
    )
