"""CPU checks on archived data, moment identities, and incomplete/incorrect comparisons."""

import gzip, json
import hashlib
import numpy as np
import pandas as pd
import torch
from mh_peira_svreg.mh_peira import second_moments, direct_mh_peira_energy
from .analysis import OUT, read, digest, paired


def check_math():
    torch.manual_seed(912)
    x = torch.randn(96, 2, 8, dtype=torch.float64, requires_grad=True)
    y = torch.stack([x[:, 0], x[:, 1].reshape(12, 8, 8).roll(4, 1).flatten(0, 1)], 1)

    def direct(t):
        return direct_mh_peira_energy(t, horizons=(1,), reg=0.1)

    s, n = second_moments(x, 1)
    c, m = second_moments(y, 1)
    torch.testing.assert_close(n, m)
    q = torch.linalg.inv(n + 0.1 * torch.eye(8, dtype=x.dtype))

    def disp(z):
        v = z[:, 0] - z[:, 1]
        return ((v @ q) * v).sum(1).mean()

    d = direct(y) - direct(x)
    b = (disp(y) - disp(x)) / 2
    torch.testing.assert_close(b, d)
    torch.testing.assert_close(d, ((s - c) * q).sum() / 2)
    gx, gy = [torch.autograd.grad(v, x, retain_graph=True)[0] for v in (b, d)]
    torch.testing.assert_close(gx, gy)
    errors = []
    for rho in [-0.25, 0, 0.01, 0.5, 0.995]:
        a = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
        u = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=a.dtype)
        z = torch.stack((a, rho * a + np.sqrt(1 - rho**2) * u), 1).unsqueeze(-1)
        h = torch.autograd.functional.hessian(
            lambda e: direct(e * z), torch.zeros((), dtype=a.dtype)
        )
        errors.append(abs(h.item() - 2 * (0.1 - rho / 0.1)))
    assert max(errors) < 1e-10
    return dict(
        identity_abs=abs((b - d).item()),
        gradient_max=(gx - gy).abs().max().item(),
        curvature_max=max(errors),
    )


def main():
    math = check_math()

    def original(x):
        return hashlib.sha256((json.dumps(x, indent=2) + "\n").encode()).hexdigest()

    plans = read(OUT / "plans.json")
    oldplans = read(OUT.parent / "cube" / "plans.json")
    switch = read(OUT / "switch.json")["completed"]
    assert len(plans) == 144 and all(plans[k] == h for k, h in switch.items())
    finals = read(OUT / "finals.json")
    for f, h in read(OUT / "design.json")["files"].items():
        if not f.startswith("runs/"):
            assert digest(f) == h
    assert (
        digest("experiments/correspondence/single.py")
        == read(OUT / "switch.json")["code"]
    )
    for f, h in read(OUT / "planner_design.json").items():
        if f.startswith("experiments/"):
            assert digest(f) == h
    support = read(OUT / "support.json")["seeds"]
    with gzip.open(OUT / "logs.jsonl.gz", "rt") as fh:
        logs = {k: v for line in fh for k, v in json.loads(line).items()}
    assert len(logs) == 24
    assert all(original(v) == finals[k]["logs"] for k, v in logs.items())
    for s, v in support.items():
        r, t = logs[s + "_L"], logs[s + "_C"]
        assert len(r) == len(t) == 2531
        assert sum(d["pairs_h1"] for d in r) == v["used"]
        assert all(
            a["pairs_h1"] == b["pairs_h1"]
            and a["step"] == b["step"]
            and a["lr"] == b["lr"]
            for a, b in zip(r, t)
        )
        assert all(r[0][k] == t[0][k] for k in ("pred", "svreg", "mh_peira_eta"))
    d = pd.read_csv(OUT / "endpoints.csv")
    assert len(d) == 72
    z = d.pivot(index="seed", columns="arm", values="Z_beyond_arm")
    q = paired(z.L - z.C)
    for k, v in read(OUT / "decision.json")["primary"].items():
        assert abs(q[k] - v) < 1e-10
    t = pd.read_csv(OUT / "planner.csv").set_index(["key", "seed", "task"])
    assert t.index.is_unique and len(t) == 9000
    seen = set()
    for src in [OUT, OUT.parent / "cube"]:
        with gzip.open(src / "traces.jsonl.gz", "rt") as fh:
            for line in fh:
                ((k, d),) = json.loads(line).items()
                assert original(d) == (plans if src == OUT else oldplans)[k]
                seed, a, *mode = k.split("_")
                gpu = int(seed) % 2 if src != OUT or k in switch else 0
                assert d["gpu"]["physical_gpu"] == gpu
                if src != OUT and a == "L":
                    continue
                key = (mode[0][0].upper() if mode else "P") + a
                assert len(d["rows"]) == 50 and len(d["solves"]) == 10
                for i, r in enumerate(d["rows"]):
                    idx = (key, int(seed), i)
                    assert idx not in seen
                    seen.add(idx)
                    err = np.linalg.norm(
                        np.array([e["pos"] for e in r["trace"]]) - r["goal"], axis=1
                    )
                    assert (err[:-1] > 0.04).all() and (err[-1] <= 0.04) == r[
                        "success"
                    ] == t.at[idx, "success"]
                    assert abs(100 * err[-1] - t.at[idx, "error_cm"]) < 0.0001
                    assert len(err) == t.at[idx, "steps"]
    assert len(seen) == len(t)
    m = (
        t.reset_index()
        .query("moved")
        .pivot(index="seed", columns=["key", "task"], values="success")
    )
    v = (m.GL - m.PL).values
    rng = np.random.default_rng(24681)
    i = rng.integers(12, size=(10000, 12))
    j = rng.integers(35, size=(10000, 35))
    ci = np.percentile(v[i[:, :, None], j[:, None, :]].mean((1, 2)), [2.5, 97.5])
    a = read(OUT / "utility.json")["primary"]
    np.testing.assert_allclose(
        [v.mean(), *ci], [a["mean"], a["cross_lo"], a["cross_hi"]]
    )
    print("PASS", math, len(seen), q, ci)


if __name__ == "__main__":
    main()
