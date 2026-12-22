"""Design sensitivity, using crossed seed and scene components and explicitly hypothetical effects."""

from analyze import *
from statistics import NormalDist


def main():
    family = rows("fresh_variance")
    quant = NormalDist().inv_cdf(1 - 0.025 / 20)
    rng = np.random.default_rng(6771)
    summary = []
    for gain in [0.03, 0.05]:
        for seeds in [8, 16, 32, 64]:
            subset = [v for v in family if int(v["seeds"]) == seeds]
            assert len(subset) == 20
            # Approximate trials under the declared independent Gaussian planning model.
            draws = 100000
            ok = np.ones(draws, dtype=bool)
            fail = 0.0
            n = 0
            for r in subset:
                sd = float(r["sd"])
                tag = r["endpoint"]
                if tag == "natural":
                    n = int(r["scenes"])
                effect = dict(
                    natural=gain, large=gain, small=gain, matched=gain, agent=0
                )[tag]
                lo = dict(natural=0, large=0, small=-0.03, matched=0, agent=-0.05)[tag]
                t = max(lo + sd * quant, 0.03 if tag == "natural" else -1.0)
                accepted = effect + sd * rng.standard_normal(draws) >= t
                ok &= accepted
                fail += 1 - accepted.mean()
            summary.append(
                dict(
                    effect=gain,
                    seeds=seeds,
                    natural=n,
                    matched=n,
                    per_arm_sweep=24,
                    joint_independent=ok.mean(),
                    union_lower=max(0, 1 - fail),
                )
            )
    tab("power", summary)
    print(summary)


if __name__ == "__main__":
    main()
