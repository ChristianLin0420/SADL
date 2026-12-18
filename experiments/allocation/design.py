"""Freeze pilot-only weights. Interpolation means a randomized policy over complete runs."""

from pathlib import Path
import json
import itertools
import numpy as np
from scipy.stats import beta, binom, norm

D = Path("docs/mh_peira/conditional/allocation")
E = D / "evidence"
FAMILIES = {
    "candidate": ["CheckCPA", "CheckResH1", "CPA"],
    "all": ["All", "CheckResH1", "CPA"],
    "residual": ["CheckResH1", "CPA"],
    "H1": ["H1", "CPA"],
    "protected": ["CheckH1", "CPA"],
    "light": ["H1", "Light03", "Light06", "CPA"],
    "dual": ["DualCPA", "CheckResH1", "CPA"],
    "resCPA": ["CheckResCPA", "CPA"],
}


def read(path):
    return json.loads(path.read_text())


def main():
    p = {}
    for case in ("pilot", "buffered", "cal"):
        folder = E / "raw" / case
        for m in read(folder / "receipt.json")["methods"]:
            data = read(folder / (m + ".json"))["metrics"]
            if case == "cal":
                gap = max(max(r["held"] - r["train"], 0) for r in data)
                eps = round(0.03 - min(0.025, np.ceil((gap + 0.001) * 1000) / 1000), 3)
                assert 0 < eps < 0.03
            else:
                p[m] = np.array([[r["arm"], r["obj"]] for r in data])
    means = {k: v.mean(0) for k, v in p.items()}
    weights = {}
    discrete = {}
    for floor in (0.94, 0.95, 0.96, 0.965, 0.97, 0.975, 0.98, 0.99):
        mix = {}
        best = {}
        for label, methods in FAMILIES.items():
            eligible = [m for m in methods if means[m][0] >= floor]
            best[label] = max(eligible, key=lambda m: means[m][1], default=None)
            options = []
            for a, b in itertools.permutations(methods, 2):
                if label in ("all", "candidate", "dual") and methods[0] not in (a, b):
                    continue
                if means[a][0] <= floor <= means[b][0]:
                    w = (means[b][0] - floor) / (means[b][0] - means[a][0])
                    options.append(
                        (w * means[a][1] + (1 - w) * means[b][1], {a: w, b: 1 - w})
                    )
            mix[label] = max(options, key=lambda a: a[0])[1] if options else None
        weights[str(floor)] = mix
        discrete[str(floor)] = best
    primary = weights["0.965"]
    pred = {
        m: sum(p[k][:, 1] * v for k, v in poly.items()) for m, poly in primary.items()
    }
    sd = {
        m: float(np.std(pred["candidate"] - v, ddof=1))
        for m, v in pred.items()
        if m != "candidate"
    }
    z = norm.ppf(1 - 0.025 / len(sd)) + norm.ppf(0.8)
    n = max(128, int(np.ceil((max(sd.values()) * z / 0.03) ** 2)))
    failures = max(i for i in range(n) if beta.ppf(0.95, i + 1, n - i) < 0.05)
    config = dict(
        eps=eps,
        gap=gap,
        n=n,
        sd=sd,
        allowed=failures,
        power=binom.cdf(failures, n, 0.01),
        detectable=z * max(sd.values()) / np.sqrt(n),
        weights=weights,
        discrete=discrete,
    )
    (D / "policy.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        {k: v for k, v in config.items() if k not in ("discrete", "weights")}, primary
    )


if __name__ == "__main__":
    main()
