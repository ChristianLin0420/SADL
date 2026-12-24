import numpy as np
import pytest
import torch
from experiments.pusht.design import (
    choose,
    classify,
    recovery,
    windows,
    problems,
    paired,
    validate_rows,
)
from engine import pilot_terms
from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from protocol import pilot_cell, cells, validate


def test_partitions_and_goals():
    lengths = np.array([40, 50, 25, 60])
    idx = windows(lengths, [0, 3])
    assert len(idx) == 22 and idx[0] == 0 and idx[-1] + 40 == sum(lengths)
    with pytest.raises(ValueError):
        windows(lengths, [0, 0])
    assert problems(lengths, [2, 3], 1)[0][0] == 3
    with pytest.raises(ValueError):
        problems(lengths, [2, 3], 2)


def test_calibration_and_loss():
    assert choose([20.0] * 32)[0] == 0.01
    for invalid in ([0.0] * 32, [float("nan")] * 32, [1000.0] * 32, [1.0] * 31):
        with pytest.raises(ValueError):
            choose(invalid)
    for c in cells().values():
        validate(c)
    c = pilot_cell(3072, 256)
    assert c["world_size"] == 1 and c["sigreg_weight"] == c["sadl_weight"] == 0
    z = torch.randn(6, 8, 8, requires_grad=True)
    p = MHPEIRALoss(8, horizons=(1,))
    sv = SVRegLoss(64)
    base, aux, metrics = pilot_terms(z, z[:, :-1], sv, p, 19)
    plain, _, _ = pilot_terms(z, z[:, :-1], sv, None, 19)
    assert torch.equal(base + 0 * aux, plain) and p.step.item() == 1
    for term in (base, aux):
        g = torch.autograd.grad(term, z, retain_graph=True)[0]
        assert all(g[:, i].norm() > 0 for i in (0, -1))
    before = {k: v.clone() for k, v in p.state_dict().items()}
    pilot_terms(z, z[:, :-1], sv, p.eval(), 19)
    for k, v in p.state_dict().items():
        assert torch.equal(v, before[k])


def test_history():
    def row(t, b=0.9, a=0.9):
        return dict(pct=t, step=t * 10, block=b, agent=a)

    parent = [row(t) for t in range(0, 45, 5)] + [row(45, 0.4), row(50, 0.5)]
    assert classify(parent) == "selective_loss"
    assert classify([row(t, 0.1) for t in range(0, 51, 5)]) == "no_acquisition"
    assert (
        classify(parent[:-2] + [row(45, 0.2, 0.1), row(50, 0.3, 0.1)])
        == "broad_failure"
    )
    assert recovery(parent + [row(55), row(60, 0.5), row(65), row(70)]) == 200
    assert recovery(parent + [row(55)]) is None
    with pytest.raises(ValueError):
        classify(parent[1:])


def test_paired_records():
    rows = [
        dict(episode=i, start=3, success=bool(i), xy_error=1.0, angle_error=0.2)
        for i in range(2)
    ]
    validate_rows(rows, [[0, 3], [1, 3]])
    for bad in (
        rows[:1],
        rows[::-1],
        [rows[0]] * 2,
        [rows[0], dict(rows[1], success=None)],
    ):
        with pytest.raises(ValueError):
            validate_rows(bad, [[0, 3], [1, 3]])
    r = paired(np.ones((3, 50)), np.zeros((3, 50)))
    assert r["mean"] == 1 and r["interval"] == [1.0, 1.0]


def test_report_comparisons():
    from experiments.pusht.report import bootstrap_block, screens

    g = np.random.default_rng(7)
    y = g.normal(size=(12, 8, 6))
    data = {
        f"{seed}_{a}": dict(
            target=y,
            episode=np.arange(12),
            pred=y if a == "B" else np.broadcast_to(y.mean((0, 1)), y.shape),
        )
        for seed in (3072, 3073, 3074)
        for a in "AB"
    }
    assert abs(bootstrap_block(data, "B")["mean"] - 1) < 1e-10
    ok = dict(
        block=dict(delta=0.05, by_seed=[0.075, 0.075, 0]),
        incremental=dict(delta=0.01),
        agent=dict(delta=-0.02),
        planning=dict(mean=-0.05),
        block_jag=dict(relative=0.1),
        agent_jag=dict(relative=0.1),
    )
    assert all(screens(ok).values())
    ok["agent_jag"]["relative"] = 0.101
    assert not all(screens(ok).values())


@pytest.mark.gpu
def test_pilot_real_model_fork(tmp_path, monkeypatch):
    from experiments.pusht import run
    from experiments.pusht.design import digest

    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / "data.json").write_text("{}")

    class Tiny:
        actions = torch.empty(1, 2)
        starts = np.arange(256)

        def batch(self, indices, images=None):
            gen = torch.Generator(device="cuda").manual_seed(int(indices[0]))
            return (
                torch.randn(len(indices), 8, 3, 224, 224, generator=gen, device="cuda"),
                torch.randn(len(indices), 8, 10, generator=gen, device="cuda"),
            )

    p = run.Run(Tiny(), 3072, "parent", 0.0, 64)
    p.update()
    p.update()
    p.save()
    path = p.path / "last.pt"
    fingerprint = digest(path)
    a = run.Run(Tiny(), 3072, "A", 0.0, 64)
    b = run.Run(Tiny(), 3072, "B", 0.0, 64)
    for r in (a, b):
        r.load(path, True)
        assert {int(v["step"]) for v in r.opt.state.values()} == {2}
        assert r.step == 2 and np.array_equal(p.order, r.order)
        assert all(
            torch.equal(v, p.model.state_dict()[k])
            for k, v in r.model.state_dict().items()
        )
        r.update()
    assert b.peira.step.item() == 1 and digest(path) == fingerprint
    torch.testing.assert_close(a.logs[0]["loss"], b.logs[0]["loss"])
    for k, v in a.model.state_dict().items():
        torch.testing.assert_close(v, b.model.state_dict()[k], rtol=1e-4, atol=1e-5)


def test_constant_route_undefined_and_fails_screen(monkeypatch):
    from experiments.pusht import report

    x = np.arange(101, dtype=np.uint8)[:, None]
    state = np.arange(101)
    static = np.ones((101, 3))
    monkeypatch.setattr(report, "features", lambda m, x: (static, static))
    monkeypatch.setattr("experiments.pusht.probe.features", report.features)
    r = report.measure_routes(None, {"agent": (x, state)})
    assert r["agent_length"] == 0 and r["agent_jag"] is None
    with pytest.raises(ValueError, match="duplicate"):
        report.measure_routes(None, {"agent": (np.zeros_like(x), state)})
    ok = dict(
        block=dict(delta=0.1, by_seed=[0.1] * 3),
        incremental=dict(delta=0.1),
        agent=dict(delta=0.0),
        planning=dict(mean=0.1),
        block_jag=dict(relative=0.0),
        agent_jag=dict(relative=None),
    )
    assert not report.screens(ok)["agent_route"]
