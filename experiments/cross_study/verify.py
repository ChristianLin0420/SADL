"""Independent tests of signs, interval scope, pairing and reported counts."""

import hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from .analysis import O, C, P, S, coef


def get(n, root=O):
    return pd.read_csv(root / (n + ".csv"))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-8)


def main():
    for manifest in ["inputs", "control_inputs"]:
        for p, h in json.loads((O / (manifest + ".json")).read_text()).items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p
    t = get("correlations")
    assert not t.duplicated(["study", "key", "signal", "target"]).any()
    assert len(t) == 652
    visual = get("visual_endpoints")
    for study, base in [("Cube", C), ("PushT", P), ("Synthetic", S)]:
        g = visual[visual.study == study] if base != S else get("synthetic")
        arms = {
            j: v.set_index("seed").sort_index().select_dtypes("number")
            for j, v in g.groupby("arm")
        }
        if base != S:
            trials = get("planner", base)
            for k, v in arms.items():
                sel = trials[trials.arm == k]
                groups = {"cem_all": sel}
                if base == C:
                    groups.update(cem_lift=sel[sel.lift], cem_movement=sel[sel.moved])
                for term, u in groups.items():
                    total = u.groupby("seed").success.sum()
                    close(v[term], u.groupby("seed").success.mean())
                    v[term] = total
                close(v.neg_energy, -v.energy)
        for key, sub in t[t.study == study].groupby("key"):
            data = arms[key] if len(key) == 1 else arms[key[0]] - arms[key[1]]
            for row in sub.itertuples():
                a, b = data[row.signal], data[row.target]
                close(row.pearson, pearsonr(a, b).statistic)
                close(row.spearman, spearmanr(a, b).statistic)
                assert a.nunique() == row.x_unique and b.nunique() == row.y_unique
                if row.target.startswith("cem_"):
                    part = row.target[4:]
                    ref = get("planning").query(
                        "study==@study and key==@key and group==@part"
                    )
                    close(row.spearman, ref[row.signal + "_spearman"].item())
        if base == S:
            assert g[g.confirmed == 1].groupby("arm").joint.sum().to_dict() == {
                "A": 20,
                "H": 62,
                "M": 62,
            }
    for k, idx, nb in [("EA", "Cube", 2), ("LA", "Cube", 7), ("EA", "PushT", 3)]:
        d = get("joint_signs").query("key==@k and study==@idx")
        assert d.both_improve.sum() == nb
        if k == "LA":
            assert d.residual_up_geometry_down.sum() == 10
    cu = get("physical_scale")
    v = cu.pivot(index="seed", columns="arm", values="clock_arm_feature_mm")
    assert 0.18 < (v.A - v.L).mean() < 0.19
    for src in ["RESULTS.md", "OUTLINE.md", "METHODS.md"]:
        for href in re.findall(r"\]\(([^)]+)\)", (O / src).read_text()):
            assert (O / href).exists(), href
    for name in (O / "figures").glob("*.png"):
        assert (
            name.read_bytes()[:4] == b"\x89PNG" and name.with_suffix(".svg").is_file()
        )
    assert len(list((O / "figures").glob("*.png"))) == 10
    assert np.isnan(coef(np.array([0.0, 0.0, 0.0]), np.arange(3))).all()
    print(
        "Verified source manifests, 652 endpoint r and rho pairs against SciPy, CEM pairing, group counts, physical scaling, report links and 10 figure pairs."
    )


if __name__ == "__main__":
    main()
