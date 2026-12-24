"""Reuse the audited five-step evaluator with an independent export root."""

from experiments.pusht_extension.train import OUT, ROOT, SEEDS, freeze, read
from experiments.pusht.data import DATA
from tools import gate2a_cadence


def prepare(key):
    here = OUT / "early" / key
    old = ROOT / key / "cem_seed42"
    new = here / "cem_seed42"
    for name, path in [
        ("cache/datasets/" + DATA.name, DATA),
        ("cache/checkpoints/model", here / "exports/pusht"),
        ("spec.json", old / "spec.json"),
    ]:
        link = new / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(path)
        assert link.resolve(strict=True) == path.resolve(strict=True)
    target = new / "hydra/.hydra/overrides.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    args = (old / "hydra/.hydra/overrides.yaml").read_text().replace(str(old), str(new))
    if not target.exists():
        target.write_text(args)
    assert target.read_text() == args


def main():
    root = OUT / "early"
    assert len(read(root / "finals.json")) == 3
    freeze(root / "data.json", read(ROOT / "data.json"))
    original = gate2a_cadence.ROOT
    try:
        gate2a_cadence.ROOT = root
        data = {}
        for seed in SEEDS:
            key = f"{seed}_C"
            prepare(key)
            data[f"{seed}_E"] = gate2a_cadence.replay(key)
        freeze(root / "primitive5.json", data)
    finally:
        gate2a_cadence.ROOT = original


if __name__ == "__main__":
    main()
