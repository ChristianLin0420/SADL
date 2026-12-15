"""Bind all split, treatment, scoring and planner choices to one run."""

from pathlib import Path
from .data import SEEDS, ARMS, PCTS
from .frames import ROOT
from experiments.pusht.design import digest, read, freeze


def main():
    paths = list(Path("experiments/cube").glob("*.py")) + list(
        Path("experiments/cube").glob("*.c")
    )
    paths += list(Path("src/mh_peira_svreg").glob("*.py"))
    paths.append(Path("experiments/cube/run.sh"))
    paths += [
        Path(name)
        for name in [
            "docs/mh_peira/Cube-proposal.md",
            "docs/mh_peira/cube/Protocol.md",
            "tests/test_cube.py",
            "src/train_mixed.py",
            "src/engine.py",
            "src/protocol.py",
            "src/model/config/eval/cube.yaml",
            "src/model/config/train/intact_goal.yaml",
            "src/model/config/train/model/intact.yaml",
            "src/model/shared_model.py",
            "src/model/jepa.py",
            "src/model/sic_solver.py",
            "src/model/collapse_study/regularizers.py",
            "src/model/utils.py",
            "eval/action_history.py",
            "experiments/pusht/design.py",
            "experiments/pusht/data.py",
            "experiments/pusht_confirm/locked.py",
            "experiments/pusht_confirm/device.py",
            "experiments/pusht_locality/supplement.py",
        ]
    ]
    paths += [
        Path("runs/cube") / k
        for k in [
            "data.json",
            "development.json",
            "scenes.json",
            "split.json",
            "actions.npy",
            "starts.npy",
            "fit.npz",
            "val.npz",
            "test.npz",
            "arm_routes.npz",
            "cube_routes.npz",
            "4299_A/cem.json",
            "4299_A/probe_dev.json",
        ]
    ]
    assert len(read(ROOT / "4299_A/cem.json")["rows"]) == 2
    records = dict(
        seeds=SEEDS,
        arms=ARMS,
        pct=PCTS,
        alpha=0.003,
        bootstrap=[24681, 10000],
        files={str(p): digest(p) for p in sorted(set(paths))},
    )
    freeze(ROOT / "freeze.json", records)
    print("Sealed", digest(ROOT / "freeze.json"))


if __name__ == "__main__":
    main()
