"""Fail closed on incomplete designs and mismatched episode records."""

from analysis import *


def main():
    a = pd.read_csv(O / "native_runs.csv")
    assert not a.duplicated(["name", "seed"]).any()
    assert len(a) == 101, len(a)
    assert (a.solves == 2).all()
    assert (a.gpu.isin([0, 1])).all()
    assert (a[a.planner == "Direct"].candidates == 0).all()
    assert (a[a.planner == "CEM"].candidates > 0).all()
    for name, n in a.groupby("name"):
        d = json.loads((V / "run" / (name + ".json")).read_text())
        assert sorted((q["seed"], q["successes"]) for q in d["seeds"]) == sorted(
            zip(n.seed, n.success)
        )
        if name.startswith("direct") or name.startswith(("intact", "sadl", "lewm")):
            assert sorted(n.seed) == [0, 1, 42]
        else:
            assert list(n.seed) == [0]
    assert len(pd.read_csv(O / "training.csv")) == 23
    assert len(pd.read_csv(O / "exposure.csv")) == 18
    assert len(pd.read_csv(O / "feedback.csv")) == 46
    assert len(pd.read_csv(O / "prefix.csv")) == 45
    assert len(pd.read_csv(O / "forward.csv")) == 36
    for k in ("pilot", "fit", "fresh"):
        d = pd.read_csv(O / (k + ".csv"))
        assert np.allclose(d.covered - d.shared, d.conflict / 2)
        assert (d.gamma_actor <= d.covered - d.own).all()
        assert (d.min_required > 0).equals(d.conflict == 1)
    for k in [*E.glob("adapt*.npy"), *E.glob("exp*.npy"), *E.glob("short*.npy")]:
        a = np.load(k)
        assert np.isfinite(a).all()
        if k.stem.startswith("adapt"):
            assert len(a) == 64
            if k.stem.endswith("_cpa"):
                assert (a[[0, 31, 63], 9:11] > 0).all()
        elif k.stem.startswith("short"):
            assert len(a) == 256
        else:
            assert len(a) == 160
    for line in (V / "weights.sha256").read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((V / path).read_bytes()).hexdigest() == digest, path
    for p in E.glob("*.json"):
        d = json.loads(p.read_text())
        assert d["gpu"] in (0, 1)
    print("All analysis checks passed.")


if __name__ == "__main__":
    main()
