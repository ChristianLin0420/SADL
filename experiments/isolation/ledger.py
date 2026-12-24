"""Audit documented seed columns and ranges before the new confirmation."""

from pathlib import Path
import csv
import json
import sys


def check(n):
    root = Path("docs/mh_peira")
    seeds = set()
    files = 0
    for path in root.rglob("*.csv"):
        if "isolation" in path.parts:
            continue
        with path.open() as handle:
            rows = csv.DictReader(handle)
            cols = set(rows.fieldnames or []) & {
                "seed",
                "training_seed",
                "donor_seed",
                "model_seed",
                "train_seed",
            }
            if not cols:
                continue
            files += 1
            for row in rows:
                for col in cols:
                    try:
                        seeds.add(int(row[col]))
                    except (ValueError, TypeError):
                        pass
    for path in root.rglob("BANK_FROZEN.json"):
        bank = json.loads(path.read_text())
        for key in ("candidate_seeds", "eligible_seeds"):
            seeds.update(bank.get(key, []))
    for pool in (
        range(400),
        range(5100, 5104),
        range(5200, 5220),
        range(5400, 5408),
        range(5500, 5540),
        range(6000, 6200),
    ):
        seeds.update(pool)
    planned = (
        set(range(12000, 12016))
        | set(range(12100, 12132))
        | set(range(11400, 11400 + n))
    )
    print(
        dict(
            csv_files=files,
            prior_ids=len(seeds),
            new_ids=len(planned),
            overlap=sorted(seeds & planned),
        )
    )
    assert len(planned) == 48 + n and not planned & seeds


if __name__ == "__main__":
    check(int(sys.argv[1]))
