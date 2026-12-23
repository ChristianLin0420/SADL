"""Descriptive audit of archived choices. Run from the SADL review checkout."""

from pathlib import Path
import csv
import json
import sys
import numpy as np

here = Path(__file__).resolve().parent
archive = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../CPA-review/Feedback/escape")
)
selection = json.loads((here / "selection.json").read_text())
saved = np.load(here / "decisions.npz")
rows = []
for k, domain in enumerate(["native", "paired"]):
    hits = []
    for b in range(*[(128, 192), (224, 288)][k]):
        with np.load(archive / "blocks" / f"{k}_{b:03d}.npz") as block:
            v = block["hit"].astype(bool)
            if k:
                v = np.stack((v[::2, :15], v[1::2, 15:]), axis=1).reshape(16, 15, 2)
            hits.append(v)
    table = np.concatenate(hits)
    assert table.shape == (1024, 15, 2)
    r = np.arange(1024)
    for i, menu in enumerate(["transform", "actors"]):
        hits = table[:, list(range(8)) if i == 0 else [0, *range(8, 15)]]
        y = hits.any(2)
        pre = hits[:, :, 0]
        early = pre.any(1)
        final = y.any(1)
        ref = y[:, 0]
        prefix = f"{i}_{domain}_"
        assert np.array_equal(saved[prefix + "labels"], y)
        for j, seed in enumerate(range(3072, 3075)):
            with np.load(archive / "scores" / f"{seed}_{i}_test.npz") as src:
                data = {
                    m: src[m][k * 1024 : (k + 1) * 1024]
                    for m in src.files
                    if src[m].ndim == 2 and src[m].shape == (2048, 8)
                }
            assert np.array_equal(data["y"], y)

            def choose(m):
                return data[m].argmax(1)

            def outcome(m):
                return y[r, choose(m)]

            method = selection[str(i)]["primary"]
            base = outcome("base")
            cpa = outcome(method)
            assert np.array_equal(choose(method), saved[prefix + "cpa"][j])
            assert np.array_equal(choose("base"), saved[prefix + "base"][j])
            grid = np.logical_or.reduce(
                [outcome(m) for m in ["base", "cpa_0.25", "cpa_1", "cpa_3"]]
            )
            step = float(method.split("_")[1])
            lin = (data["base"] + step * data["delta"]).argmax(1)
            able = (~base) & final

            def count(v):
                return int(v.sum())

            rows.append(
                dict(
                    domain=domain,
                    menu=menu,
                    seed=seed,
                    n=len(y),
                    reference=count(ref),
                    reference_first=count(pre[:, 0]),
                    oracle=count(final),
                    union_oracle=count(table.any((1, 2))),
                    first_oracle=count(early),
                    mixed=count(final & ~y.all(1)),
                    mixed_first=count(early & ~pre.all(1)),
                    first_tied_final_mixed=count(~early & final & ~y.all(1)),
                    base=count(base),
                    base_rescuable=count(able),
                    base_rescuable_only_late=count(able & ~early),
                    bound_switches=count(choose("eta_bound") != choose("base")),
                    linear_rescue=count(~base & y[r, lin]),
                    linear_harm=count(base & ~y[r, lin]),
                    selected_switches=count(choose(method) != choose("base")),
                    rescue=count(~base & cpa),
                    harm=count(base & ~cpa),
                    grid_possible_rescue=count(~base & grid),
                    base_or_grid_or_reference=count(grid | ref),
                    rescues_vs_release=count(cpa & ~ref),
                    harms_vs_release=count(ref & ~cpa),
                    harm_vs_release_late=count(ref & ~cpa & ~pre[:, 0]),
                    new_wins_only_late=count(cpa & ~ref & ~pre[r, choose(method)]),
                )
            )
with (here / "opportunity_next.csv").open("w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
