"""Commit to production inputs and acceptance rules before any study update."""

from pathlib import Path
from experiments.pusht.design import digest, read, freeze
from .match import ROOT, OLD, K, SEEDS


def main():
    paths = [
        Path("docs/mh_peira/correspondence/PROTOCOL.md"),
        ROOT / "smoke.json",
        ROOT / "support.json",
        OLD / "freeze.json",
        OLD / "finals.json",
    ]
    paths.extend(
        Path("experiments/correspondence") / p
        for p in [
            "__init__.py",
            "match.py",
            "run.py",
            "smoke.py",
            "measure.py",
            "freeze.py",
            "run.sh",
        ]
    )
    for k, h in read(OLD / "freeze.json")["files"].items():
        assert digest(k) == h, k
    for s in SEEDS:
        d = read(ROOT / "support.json")["seeds"][str(s)]
        assert d["used"] >= 0.95 * d["total"]
        assert digest(OLD / f"{s}_A/parent.pt") == d["parent"]
    freeze(
        ROOT / "design.json",
        dict(
            seeds=SEEDS,
            k=K,
            arms="LC",
            bootstrap=[24681, 10000],
            files={str(p): digest(p) for p in paths},
        ),
    )


if __name__ == "__main__":
    main()
