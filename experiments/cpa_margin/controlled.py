"""Exact controlled-sweep errors used in the prior acquisition study."""

from .analyze import *


def main():
    rng = np.random.default_rng(952347)

    def weights(n):
        return rng.multinomial(n, np.ones(n) / n, size=20000) / n

    sw = weights(4)
    data = []
    for tag in ("agent", "block", "rotation"):
        cw = weights(24)

        def curve(s, k):
            if k in ("A", "S", "H", "RC", "RF"):
                return read(J / "score" / f"{s}_{k}.json")["probe"]["Z"][tag]["error"]
            return read(O / f"{s}_sweep.json")[k][tag]

        for k in ["A"] + K:
            v = np.asarray([curve(s, k) for s in S])
            r = np.asarray([curve(s, "CPA") for s in S]) - v
            a, b = np.quantile(((sw @ r) * cw).sum(1), [0.025, 0.975])
            data.append(
                dict(
                    measure=tag,
                    mode=k,
                    error=v.mean(),
                    CPA_minus_ref=r.mean(),
                    low=a,
                    high=b,
                )
            )
    table("controlled", data)


if __name__ == "__main__":
    main()
