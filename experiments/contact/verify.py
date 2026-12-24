"""Check release hashes and disposition without importing numerical libraries."""

import hashlib, csv, json
from pathlib import Path

D = Path("docs/mh_peira/conditional/contact")


def verify():
    for name in ["frozen.sha256", "SHA256SUMS"]:
        lines = (D / name).read_text().splitlines()
        for row in lines:
            h, path = row.split("  ", 1)
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != h:
                raise ValueError(path)
        print(name, len(lines), "verified")
    for name, n in [
        ("steps.csv", 272),
        ("forecast.csv", 128),
        ("policy.csv", 576),
        ("ranks.csv", 10240),
        ("replay.csv", 16),
        ("risk.csv", 464),
    ]:
        rows = list(csv.DictReader((D / "evidence" / name).open()))
        assert len(rows) == n and {int(r["seed"]) for r in rows} == set(
            range(11200, 11216)
        )
    j = json.loads((D / "evidence/decision.json").read_text())
    assert (
        j["target"]
        and j["replay"]
        and not (j["optimizer"] or j["forecast"] or j["eligible_for_joint"])
    )
    print("All archived training IDs and gate outcomes verified")


if __name__ == "__main__":
    verify()
