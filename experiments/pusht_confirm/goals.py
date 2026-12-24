"""Post hoc decomposition by start-to-goal block movement. No model selection."""

import argparse
import json
import numpy as np
import pandas as pd
from .verify import ROOT, table


def extract():
    import h5py
    from experiments.pusht.data import DATA

    rows = []
    with h5py.File(DATA) as f:
        for ep, start in json.loads((ROOT / "partition.json").read_text())["planning"]:
            i = int(f["ep_offset"][ep]) + start
            assert start + 25 < int(f["ep_len"][ep])
            d = f["state"][i + 25].astype(float) - f["state"][i].astype(float)
            rows.append(
                dict(
                    episode=ep,
                    start=start,
                    pusher_px=np.linalg.norm(d[:2]),
                    block_px=np.linalg.norm(d[2:4]),
                    rotation_rad=abs(np.angle(np.exp(1j * d[4]))),
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "goals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    p = table("planner").merge(
        table("goals"), on=["episode", "start"], validate="many_to_one"
    )
    assert len(p) == 2000
    p["changed"] = (p.block_px != 0) | (p.rotation_rad != 0)
    p["outside_block_tolerance"] = (p.block_px >= 20) | (p.rotation_rad >= np.pi / 9)
    assert not p[(p.xy_error == 0) & (p.angle_error == 0)].changed.any()
    rows = []
    for name, mask in [
        ("identical", ~p.changed),
        ("changed", p.changed),
        ("outside", p.outside_block_tolerance),
        ("within", ~p.outside_block_tolerance),
    ]:
        part = p[mask]
        g = part.groupby("arm")
        n = part.episode.nunique()
        assert (g.size() == 10 * n).all()
        rng = np.random.default_rng(261216)
        s = rng.integers(0, 10, (10000, 10))
        t = rng.integers(0, n, (10000, n))
        for metric in ["success", "xy_error", "angle_error"]:
            x = part.pivot(
                index="seed", columns=["arm", "episode"], values=metric
            ).astype(float)
            d = (x.E - x.A).to_numpy() * (1 if metric == "success" else -1)
            lo, hi = np.quantile(
                d[s[:, :, None], t[:, None, :]].mean((1, 2)), [0.025, 0.975]
            )
            rows.append(
                dict(
                    subset=name,
                    tasks=n,
                    metric=metric,
                    **g[metric].mean().to_dict(),
                    gain_EA=d.mean(),
                    lower=lo,
                    upper=hi,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "goal_subsets.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
