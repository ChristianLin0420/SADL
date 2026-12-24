"""Numerical falsification tests and an explicitly nonguaranteed paired example."""

import json
from pathlib import Path
from mh_peira_svreg.dynamic import *


def run():
    rng = np.random.default_rng(8701)
    row = lambda: np.linalg.qr(rng.standard_normal((2, 2)))[0]
    a = np.diag([3.0, 1.0])
    b = np.diag([2.0, 0.0])
    assert min(np.diag(a - b)) == 1 and min(np.diag(a - b[::-1, ::-1])) == -1
    u, v = np.eye(4)[:2], np.eye(4)[2:]
    g = Stratum(u, u, v, v)
    m, info = solve([g])
    assert certified(info["audit"]) and abs(info["audit"]["margin"] - 1) < 1e-6
    assert np.linalg.norm(m - np.diag([1, 1, 0, 0])) < 1e-5
    h, status = solve([Stratum(u, u, u, u)])
    assert not certified(audit([Stratum(u, u, u, u)], h))
    assert solve([Stratum(u, u, v, v, ej=2)])[1]["status"] == "unsupported"
    g = Stratum(u, u, v, v, rf=0.01, rv=0.02, ej=0.01, el=0.01)
    m, info = solve([g])
    assert 0.96999 < info["audit"]["margin"] <= 0.970001
    rot = []
    bounds = []
    regrets = []
    check = []
    for i in range(500):
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        x = q @ np.diag(rng.uniform(0, 0.5, size=4)) @ q.T
        np.testing.assert_allclose(unpack(pack(x)), x, atol=1e-13)
        f, o = row(), row()
        t = Stratum(f @ u, f @ u, o @ v, o @ v)
        rot.append(abs(t.audit(x)["margin"] - Stratum(u, u, v, v).audit(x)["margin"]))
        r, s = rng.normal(size=(2, 2, 4))
        dr, ds = 0.01 * rng.normal(size=(2, 2, 4))
        change = sym((r + dr) @ x @ (s + ds).T) - sym(r @ x @ s.T)
        delta = perturbation(r, s, np.linalg.norm(dr, 2), np.linalg.norm(ds, 2))
        bounds.append(np.linalg.norm(change, 2) / delta)
        scores, y = rng.normal(size=(2, 32))
        error = scores - y
        assert np.isclose(
            np.mean((error[None] - error[:, None]) ** 2),
            2 * np.mean(center(error) ** 2),
        )
        np.testing.assert_allclose(center(error + 10), center(error), atol=1e-13)
        regrets.append(
            (y.max() - y[scores.argmax()])
            / (np.sqrt(2) * np.linalg.norm(center(error)))
        )
        if i < 10:
            gg = Stratum(f @ u, f @ u, o @ v, o @ v)
            check.append(abs(solve([gg])[1]["audit"]["margin"] - 1))
    assert (
        max(rot) < 1e-12
        and max(bounds) < 1.00001
        and max(regrets) < 1.00001
        and max(check) < 1e-6
    )
    assert abs(guard_radius(256, 100) - 0.24369) < 0.001
    return dict(
        trials=500,
        rotation_max=max(rot),
        sdp_rotation_max=max(check),
        perturbation_ratio=max(bounds),
        regret_ratio=max(regrets),
        regularized_margin=info["audit"]["margin"],
        guard_256=guard_radius(256, 100),
        guard_128=guard_radius(128, 100),
        vacuous_mask_rejected=True,
        offset_invariance=True,
    )


if __name__ == "__main__":
    out = run()
    Path("docs/mh_peira/conditional/dynamic/theory.json").write_text(
        json.dumps(out, indent=2)
    )
    print(out)
