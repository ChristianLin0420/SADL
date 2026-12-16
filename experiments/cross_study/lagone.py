"""Read all 40 original, hash-checked PushT training traces without extracting them."""

import hashlib, json, tarfile
import numpy as np
from .analysis import O, P, read, table, save, estimates, summarize, effects


def main():
    rows = []
    refs = read(P / "finals.json")
    with tarfile.open(O / "pusht_traces.tar.gz", "r:gz") as tar:
        assert sorted(tar.getnames()) == sorted(k + "/curve.json" for k in refs)
        for k, ref in refs.items():
            b = tar.extractfile(k + "/curve.json").read()
            assert hashlib.sha256(b).hexdigest() == ref["curve"]
            for v in json.loads(b):
                w = np.array(v["spectrum_h1"])
                assert (
                    w.shape == (192,)
                    and np.isfinite(w).all()
                    and np.all(np.diff(w) >= 0)
                )
                power = np.sort(w**2)[::-1]
                if power.sum() > 0:
                    power = power / power.sum()
                else:
                    power[:] = np.nan
                rows.append(
                    dict(
                        seed=int(k[:4]),
                        arm=k[-1],
                        pct=v["pct"],
                        align=v["align_h1"],
                        commutator=v["commutator_h1"],
                        top1=power[0],
                        top4=power[:4].sum(),
                        negative=(
                            np.sum(w[w < 0] ** 2) / np.sum(w**2)
                            if np.sum(w**2) > 0
                            else np.nan
                        ),
                        agent=v["agent"],
                        block=v["block"],
                        rank=v["rank"],
                        energy=v["energy"],
                    )
                )
    t = save("pusht_lag1", rows)
    r = table(P / "curves.csv")
    for col in ["agent", "block", "rank", "energy"]:
        index = ["seed", "arm", "pct"]
        np.testing.assert_allclose(
            t.set_index(index)[col].sort_index(), r.set_index(index)[col].sort_index()
        )
    v = []
    for (s, a), g in t.groupby(["seed", "arm"]):
        g = g.sort_values("pct")
        for key in ["align", "commutator", "top4", "negative"]:
            for tar in ["agent", "block"]:
                for trans in ["levels", "changes"]:
                    z = g if trans == "levels" else g[[key, tar]].diff()
                    v.append(
                        dict(
                            study="PushT",
                            seed=s,
                            arm=a,
                            part="entire",
                            signal=key,
                            target=tar,
                            transform=trans,
                            **estimates(z[key], z[tar], False)
                        )
                    )
    save("lag1_trajectory_summary", summarize(save("lag1_trajectory", v)))
    save("lag1_effects", effects(t[t.pct == 100], ["EA", "ML"], "PushT")[0])


if __name__ == "__main__":
    main()
