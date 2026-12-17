"""Audit independent goal assignment, paired CEM proposals and replay records."""

import argparse

import h5py
import numpy as np

from experiments.action_ranking.bank import CUBE, ROOT as RANKING
from experiments.pusht.design import digest, freeze, read
from .design import DEST, ROOT, TOL


def audit_cases():
    spec = read(ROOT / "design.json")
    data = read(CUBE / "split.json")
    assert digest(CUBE / "split.json") == spec["split_sha"]
    assert read(ROOT / "dataset_receipt.json")["sha256"] == spec["data_expected_sha"]
    prev = set(data["plan"]) | {r["ep"] for r in read(RANKING / "design.json")["tasks"]}
    cases = spec["cases"]
    assert len({r["ep"] for r in cases}) == len(cases)
    assert set(spec["fit"]) | set(spec["calibration"]) == set(data["fit"])
    assert not set(spec["fit"]) & set(spec["calibration"])
    # Verify only the development cases until the gate authorizes confirmation.
    authorized = (ROOT / "development_decision.json").is_file() and read(ROOT / "development_decision.json")["advance"]
    with h5py.File(DEST, "r") as f:
        for row in cases:
            assert row["ep"] in data[row["split"]] and row["ep"] not in prev
            if row["split"] == "test" and not authorized:
                continue
            pos = f["privileged_block_0_pos"]
            i = row["ep"] * 201 + row["start"]
            dz = pos[i + 25, 2] - pos[i, 2]
            assert (dz > TOL if row["direction"] == "lift" else dz < -TOL)
    return data


def audit_banks(phase, split, seed):
    base = ROOT / f"{phase}_{seed}_L_base"
    modes = ("matched", "random") if phase == "val" else ("matched",)
    mode_paths = [ROOT / f"{phase}_{seed}_L_{m}" for m in modes]
    donors = []
    store = ROOT / "library.npz"
    with np.load(store) as library:
        training = dict(zip(library["indices"], library["raw"], strict=True))
    assert set(index // 201 for index in training) <= set(split["train"])
    seen = 0
    for source in sorted(base.glob("bank_0_*.npz")):
        with np.load(source) as a:
            start = {int(task): i for i, task in enumerate(a["task"])}
            for d in mode_paths:
                file = d / source.name
                if not file.is_file():
                    continue
                with np.load(file) as b:
                    np.testing.assert_array_equal(a["raw"][[start[t] for t in b["task"]], 0, :120],
                                                  b["raw"][:, 0, :120])
                    np.testing.assert_array_equal(a["start_state"][[start[t] for t in b["task"]]],
                                                  b["start_state"])
                    assert b["raw"].shape[1:] == (8, 160, 25, 5)
                    assert b["elite"].shape[1:] == (8, 16)
                    assert np.max(np.abs(b["raw"])) <= 1.0
                    for ix, sequence in enumerate(b["donors"]):
                        selected = [int(k) for k in sequence if k >= 0]
                        assert len({k // 201 for k in selected}) == len(selected)
                        np.testing.assert_allclose(b["raw"][ix, 0, 120:120 + len(selected)],
                                                   np.stack([training[k] for k in selected]).clip(-1, 1),
                                                   atol=2e-7, rtol=0.)
                        assert np.max(np.abs(b["raw"][ix, :4, 120:120 + len(selected), :, 4]
                                             - b["raw"][ix, :4, 140:140 + len(selected), :, 4])) == 0.
                        donors.extend(selected)
                        seen += 1
    assert seen
    return dict(phase=phase, checkpoint=f"{seed}_L", audited_banks=seen,
                unique_donor_windows=len(set(donors)), exact_unmodified_slots=True, exact_same_start=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=4300)
    args = ap.parse_args()
    split = audit_cases()
    evidence = audit_banks(args.phase, split, args.seed)
    freeze(ROOT / f"bounds_{args.phase}_receipt.json", evidence)
    print(evidence, flush=True)


if __name__ == "__main__":
    main()
