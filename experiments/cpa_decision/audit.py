"""Audit binary receipts, paired fallbacks and actual visual context examples."""

from .analysis import *
from .tasks import R
import hashlib


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check():
    for s in SEEDS:
        for m in METHODS + ["actions", "rgb"]:
            tag = f"{s}_{m}"
            rec = read(tag + ".json")
            assert digest(R / (tag + ".pt")) == rec["sha"]
            if m in METHODS:
                assert digest(R / (tag + ".npy")) == rec["features"]
        if s in [4200, 4207, 4208]:
            a, b = [np.load(D / f"{s}_{m}.npz") for m in ["H1", "CPA"]]
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    print(
        "Verified 50 feature arrays, 70 joint heads, all three H1 fallback score tensors"
    )


def illustrations():
    # Representative task nearest median target motion for each paired switch outcome.
    df = pd.read_csv(A / "decisions.csv.gz")
    f = df[(df.seed == 4201) & (df.rule == "switch")].pivot(
        index="task", columns="method", values="success"
    )
    y = np.load(D / "test_truth.npz")
    magnitude = distances(y["goal"], y["initial"])[:, 3]
    ids = []
    for sign in [1, -1]:
        ix = np.flatnonzero((f.CPA - f.H1).to_numpy() == sign)
        ids.append(ix[np.argmin(abs(magnitude[ix] - np.median(magnitude[ix])))])
    np.savez_compressed(
        D / "scenes.npz",
        ids=ids,
        frames=np.stack([np.load(R / f"frame{N+C+i}.npy") for i in ids]),
    )


if __name__ == "__main__":
    check()
    illustrations()
