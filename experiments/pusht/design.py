"""Fixed decisions, independent of training, planning and held-out scores."""

import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (3072, 3073, 3074)
SHA = "b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb"


def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def freeze(path, obj):
    path = Path(path)
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and data != path.read_text():
        raise ValueError(f"Conflicting frozen record: {path}")
    if not path.exists():
        with path.open("x") as f:
            f.write(data)


def windows(lengths, episodes):
    offsets = np.r_[0, np.cumsum(lengths)]
    if (
        len(set(episodes)) != len(episodes)
        or min(episodes) < 0
        or max(episodes) >= len(lengths)
    ):
        raise ValueError("invalid episode IDs")
    return np.concatenate(
        [np.arange(offsets[e], offsets[e + 1] - 39) for e in episodes]
    )


def problems(lengths, episodes, n, seed=42):
    rng = np.random.default_rng(seed)
    ids = np.array(episodes)
    selected = rng.choice(ids[lengths[ids] >= 26], n, replace=False)
    return sorted([[int(e), int(rng.integers(0, lengths[e] - 25))] for e in selected])


def choose(ratios):
    r = np.asarray(ratios)
    if r.shape != (32,) or not np.isfinite(r).all() or min(r) <= 0:
        raise ValueError("invalid development gradient norms")
    a = np.array([0.001, 0.003, 0.01, 0.03, 0.1])
    med = np.median(r) * a
    i = np.abs(np.log(med / 0.2)).argmin()
    if not 0.05 <= med[i] <= 0.5:
        raise ValueError(f"gradient ratio out of bounds {med}")
    return float(a[i]), dict(zip(map(str, a), med.tolist()))


def classify(curve):
    if [c["pct"] for c in curve] != list(range(0, 51, 5)):
        raise ValueError("missing parent snapshot")
    b, a = np.array([[c["block"], c["agent"]] for c in curve]).T
    if not np.isfinite([a, b]).all():
        raise ValueError("invalid validation curve")
    if np.all(b[-2:] < 0.7) and np.all(a[-2:] < 0.7):
        return "broad_failure"
    if not ((b[:8] >= 0.7) & (b[1:9] >= 0.7)).any():
        return "no_acquisition" if np.all(b[-2:] < 0.7) else "ambiguous"
    if np.all(b[-2:] < 0.7) and np.all(a[-2:] >= 0.7):
        return "selective_loss"
    return "retained" if np.all(b[-2:] >= 0.7) else "ambiguous"


def recovery(curve):
    start = next(c["step"] for c in curve if c["pct"] == 50)
    last = None
    for c in curve:
        if c["pct"] > 50 and min(c["block"], c["agent"]) >= 0.7:
            if last == c["pct"] - 5:
                return c["step"] - start
            last = c["pct"]
    return None


def validate_rows(rows, tasks):
    if [[r["episode"], r["start"]] for r in rows] != tasks or len(
        set(r["episode"] for r in rows)
    ) != len(tasks):
        raise ValueError("unpaired CEM tasks")
    for r in rows:
        if (
            type(r["success"]) is not bool
            or not np.isfinite([r["xy_error"], r["angle_error"]]).all()
        ):
            raise ValueError("missing success or pose")


def paired(treatment, control):
    delta = treatment - control
    if delta.shape[0] != len(SEEDS) or not np.isfinite(delta).all():
        raise ValueError("incomplete pairs")
    idx = np.random.default_rng(24680).integers(
        0, delta.shape[1], (10000, delta.shape[1])
    )
    means = delta.mean(0)[idx].mean(1)
    return dict(
        mean=float(delta.mean()),
        by_seed=delta.mean(1).tolist(),
        interval=np.quantile(means, [0.025, 0.975]).tolist(),
    )
