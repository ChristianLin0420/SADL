"""Exploratory follow-up on fresh seeds. Hold total alignment weight fixed."""

import csv
from pathlib import Path
import torch
from .contact import data, train


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    seeds = list(range(5300, 5320))
    ds = [data(s, "scarce", "test") for s in seeds]
    with Path("docs/mh_peira/conditional/evidence/dose.csv").open("w") as f:
        writer = None
        for fraction in [0.0, 0.25, 0.50, 0.75, 1.0]:

            def write(row):
                nonlocal writer
                row["fraction"] = fraction
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)

            train(
                ds,
                seeds,
                "scarce",
                "CPA",
                600,
                0.1,
                "test",
                "cpu",
                write,
                fraction=fraction,
            )
            f.flush()


if __name__ == "__main__":
    main()
