"""Write the training contract without starting a single-card training run."""

from .design import OUT, SEEDS, ARMS, read, digest, freeze, sources


def main():
    dev = read(OUT / "development.json")
    assert (
        dev["sources"] == sources()
        and dev["replay"]
        and dev["partition"] == digest(OUT / "partition.json")
    )
    freeze(
        OUT / "freeze.json",
        dict(
            sources=sources(),
            dev=digest(OUT / "development.json"),
            partition=digest(OUT / "partition.json"),
            ridges=digest(OUT / "ridges.json"),
            seeds=SEEDS,
            arms=ARMS,
            steps=5017,
            batch=256,
            active=2509,
            alpha=0.003,
            bootstrap=[24680, 10000],
        ),
    )


if __name__ == "__main__":
    main()
