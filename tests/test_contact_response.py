import torch, numpy as np, pandas as pd
from mh_peira_svreg.contact_response import prefix, product, profiled, predict
from mh_peira_svreg.guard_step import program, residual
from mh_peira_svreg.allocation import CrossFit
from pathlib import Path


def test_moment_exact():
    a = np.sqrt(2) * np.vstack([np.eye(2), -np.eye(2)])
    A = np.array([[0, 0.4], [0.5, 0]])
    for c in (0, 1):
        y = 3.1 + (c - 0.05) * a @ A.T
        np.testing.assert_allclose(
            product(y, a).mean(0).reshape(2, 2), (c - 0.05) * A, atol=1e-14
        )


def test_no_lookahead():
    z = torch.randn(12, 3)
    a = torch.randn(12, 5, 2)
    for j in range(5):
        b = a.clone()
        b[:, j:] += 100
        torch.testing.assert_close(prefix(z, a)[:, : j + 1], prefix(z, b)[:, : j + 1])


def test_solve():
    torch.manual_seed(56)
    rand = lambda *s: torch.randn(*s, dtype=torch.double)
    w = rand(3, 8).requires_grad_()
    A, B = [(rand(80, 8), rand(80, 4)) for _ in range(2)]
    fn = lambda w: profiled(w, A, B)
    assert torch.autograd.gradcheck(fn, w)
    v = w.detach().numpy().T
    y = predict(A[0].numpy() @ v, A[1].numpy(), B[0].numpy() @ v)
    np.testing.assert_allclose(((y - B[1].numpy()) ** 2).sum(1).mean(), fn(w).item())


def test_full_guard():
    torch.manual_seed(9)
    w = torch.randn(3, 8, dtype=torch.double)
    guard = CrossFit(torch.randn(1, 16, 10, 8, dtype=torch.double), w.T[None], 0.015)
    a = torch.randn_like(w)
    f = lambda z: residual(guard.folds[0], z)
    z = w + 0.02 * a
    torch.testing.assert_close(
        torch.linalg.matrix_norm(f(z), 2) ** 2, guard.errors(z.T[None])[0, 0]
    )
    assert torch.autograd.gradcheck(f, z.requires_grad_())
    d, ok, _ = program(w, guard, a, a, w * 0 + 1, 0 * w, 0.003)
    assert ok and (a * d).sum() < 0 and guard.errors((w + d).T[None]).max() < 0.015


def test_original_records():
    root = Path("docs/mh_peira/conditional")
    e = root / "contact/evidence"
    old = pd.read_csv(root / "isolation/evidence/updates.csv").query("model=='C10'")
    d = pd.read_csv(e / "steps.csv")
    for m, k in [("base", "half"), ("new", "augmented")]:
        np.testing.assert_allclose(
            old[old.method == m].change,
            d[(d["mode"] == "normalized") & (d.method == k)].obj,
            atol=1e-9,
        )
    assert d.guard.max() <= 0.015 and d.independent.max() <= 0.03
    p = pd.read_csv(e / "policy.csv")
    assert len(p) == 16 * 2 * 2 * 9
    check = pd.read_csv(e / "substitute.csv").query("start=='code'")
    pair = p.merge(check, on=["panel", "model", "seed", "method"])
    assert len(pair) == 128
    np.testing.assert_allclose(pair.regret_x, pair.regret_y, atol=1e-7)
    assert pd.read_csv(e / "replay.csv").weights.max() == 0
