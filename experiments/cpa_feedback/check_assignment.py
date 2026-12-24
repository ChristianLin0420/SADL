"""Check the proposed assignment and single-context bounds on archived binary returns."""

from pathlib import Path
import numpy as np


def check(q, s):
    residual = s - q
    common = np.ptp(residual.mean(1), axis=1)
    interaction = np.ptp(residual[:, 1] - residual[:, 0], axis=1) / 2
    chosen = np.take_along_axis(q, s.argmax(2, keepdims=True), axis=2)[:, :, 0]
    regret = (q.max(2) - chosen).max(1)
    assert np.all(regret <= common + interaction + 1e-12)

    def swap_gap(r):
        x = r[:, 1] - r[:, 0]
        return (x[:, :, None] - x[:, None, :]) / 2

    labeled, predicted = swap_gap(q), swap_gap(s)
    np.testing.assert_allclose(
        abs(predicted - labeled).max((1, 2)), interaction, atol=1e-12
    )
    loss = np.maximum(labeled, 0) - np.where(predicted >= 0, labeled, 0)
    assert np.all(loss.max((1, 2)) <= interaction + 1e-12)
    return common, interaction, regret


def main():
    folder = Path("docs/mh_peira/conditional/feedback")
    rng = np.random.default_rng(3784)
    total = 0
    for name in ["fit", "pilot", "fresh"]:
        q = np.load(folder / (name + "_hits.npz"))["hits"].any(-1).astype(float)
        s = rng.normal(size=q.shape)
        a, b, _ = check(q, s)
        _, biased, _ = check(q, s + rng.normal(size=(len(q), 1, q.shape[2])))
        np.testing.assert_allclose(b, biased)
        a2, b2, _ = check(q, s + rng.normal(size=(len(q), 2, 1)))
        np.testing.assert_allclose(a, a2)
        np.testing.assert_allclose(b, b2)
        total += len(q)
    q = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    a, b, loss = check(q, q + np.array([0.0, 0.0, 2.0]))
    assert b.item() == 0 and loss.item() == 1
    a, b, loss = check(q, q[:, ::-1])
    assert a.item() == 0 and loss.item() == 1
    print(
        f"Passed on {total} archived roots, each with three score variants, plus two counterexamples."
    )


if __name__ == "__main__":
    main()
