"""Reuse the prior decoder, budgets, proposals and random numbers with cached features."""

from .cache import *
from experiments.cpa_encoder_dynamics.score import small
from experiments.cpa_decision import fit as f
from experiments.cpa_timing.score import fixed
from experiments.cpa_timing.probes import label


def run(s):
    setup(f"decisions{s}")
    f.T = 128
    fit = dict(np.load(f.D / "fit.npz"))
    val = dict(np.load("runs/cross/val.npz"))
    natural = dict(np.load(C / "natural.npz"))
    pairs = {}
    for tag in ["paired", "conflict"]:
        a = np.load(C / f"{tag}.npz")["actions"]
        pairs[tag] = dict(
            actions=a.repeat(2, 0), context=np.zeros((2 * len(a), 10, 2), "f")
        )
    alt = np.load("runs/cross/new_sweeps.npz")
    labels = {k: alt[k + "y"] for k in ["agent", "block", "rotation"]}
    labels["train"] = label(np.load("runs/visual/data.npz")["state"][512:768])
    if s == 7540:
        np.savez_compressed(O / "paths.npz", **labels)
    start = time.time()

    def evaluate(k, arm, mapping=None):
        tag = f"{s}_{k}_{arm}"
        if arm == "original":
            m = load(s, k)
            for key in ["decision", "paired", "conflict", "natural"]:
                z = small(m, frames(key))[0].astype("f")
                np.save(R / f"exact{s}_{k}_{key}.npy", z)
            del m

        def get(key):
            src = R / f"exact{s}_{k}_{key}.npy"
            z = np.load(src) if src.exists() else np.load(R / f"{s}_{k}_{key}.npz")["z"]
            if mapping is not None:
                g = np.load(R / f"pc{s}_{k}_{key}.npy")
                z = z + (
                    (g @ mapping["delta"])[:, None] * mapping["row"][None, :]
                ).astype("f")
            return z

        z = get("decision").reshape(-1, 4, 192)
        _, valscore, history, w = f.train_head(s, fit, val, z)
        q = {"validation": valscore[:, :, 0]}
        measures = {}
        for t in ["natural", "paired", "conflict"]:
            zz = get(t)
            if t == "natural":
                b = natural
                zz = zz.reshape(-1, 4, 192)
            else:
                b = pairs[t]
                v = zz.reshape(-1, 3, 192)
                zz = np.stack([v[:, :2]] * 3 + [v[:, 2:].repeat(2, 1)], 2).reshape(
                    -1, 4, 192
                )
            for name, head in [
                ("refit", w),
                ("acquired", ref.get("A", w)),
                ("incumbent", ref.get("101", w)),
            ]:
                q[t + "_" + name] = fixed(head, b, zz)
            if k == "101":
                if arm == "original":
                    orig[t] = zz
                q[t + "_reverse"] = fixed(w, b, orig[t])
        x = get("train").astype("d")
        a = (x - x.mean(0)) / x.std(0).clip(1.0e-8)
        y = labels["train"]
        W = (
            np.linalg.solve(a.T @ a + np.eye(192), a.T @ (y - y.mean(0)))
            / x.std(0).clip(1e-8)[:, None]
        )
        for j, t in enumerate(["agent", "block", "rotation"]):

            def diff(a):
                b = a[:, 2 * j : 2 * j + 2].reshape(-1, 41, 2)
                return b - b[:, :1]

            y = diff(labels[t])
            hat = diff(get("sweeps").reshape(3, -1, 192)[j] @ W)
            q[t] = np.linalg.norm(hat - y, axis=(1, 2)) / np.linalg.norm(y, axis=(1, 2))
        assert all(np.isfinite(v).all() for v in q.values())
        if arm == "original":
            base = np.load(O.parent / "encoder_dynamics" / f"score_{s}_{k}.npz")
            for t in ["natural", "paired", "conflict"]:
                actual = q[t + "_refit"]
                prior = base[t].reshape(actual.shape)
                measures[t] = float(np.max(abs(prior - actual)))
                assert np.array_equal(actual.argmax(-1), prior.argmax(-1)), measures
            ref[k] = w
        np.savez_compressed(O / f"decision_{tag}.npz", **q)
        write(
            O / f"decision_{tag}.json",
            dict(
                seconds=time.time() - start,
                check=measures,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )
        print(tag, measures, time.time() - start, flush=True)

    ref = {}
    orig = {}
    for k in ["A", "101", "100", "H"]:
        evaluate(k, "original")
    p = O / f"proposal_{s}_101.npz"
    for _ in range(600):
        if p.exists():
            break
        time.sleep(2)
    else:
        raise TimeoutError("projection solve")
    with np.load(p) as data:
        for name, v in zip(data["names"], data["delta"]):
            evaluate("101", str(name), dict(delta=v, row=data["row"]))


if __name__ == "__main__":
    run(int(sys.argv[1]))
