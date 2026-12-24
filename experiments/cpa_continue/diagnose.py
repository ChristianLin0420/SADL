"""Descriptive only. Recompute saved validation readers on CPU, with no fitting."""

import sys, itertools, math, csv, hashlib
from pathlib import Path
import numpy as np
import torch
from .screen import Net, inputs, own, cols
from .transition import Model

torch.set_num_threads(2)
T = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("../CPA-review/Feedback/continuation")
)
H = Path("docs/mh_peira/conditional/continuation")


def write(name, rows):
    with (H / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(split, seed):
    parts = [
        dict(np.load(T / f"out/t{6*seed+f:02d}.npz"))
        for f in (range(5) if split == "folds" else [5])
    ]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


events = []
for split, seed in itertools.product(["folds", "validation"], range(3)):
    a = read(split, seed)
    for k, domain in enumerate(["native", "paired"]):
        d = {key: v[(a["te"] >= 1280) == k] for key, v in a.items()}
        y, h = d["y"], d["h"]

        def pick(key):
            i = (
                d[key + "_factor"].argmax(1)
                if key != "release"
                else np.zeros(len(y), int)
            )
            return i, y[np.arange(len(y)), i], h[np.arange(len(y)), i]

        for r, m in [
            ("release", "mse"),
            ("release", "effects"),
            ("frozen", "mse"),
            ("frozen", "effects"),
            ("mse", "effects"),
        ]:
            i, b, e = pick(r)
            j, c, f = pick(m)
            gain = c > b
            loss = c < b
            res = dict(
                split=split,
                domain=domain,
                seed=3072 + seed,
                reference=r,
                method=m,
                n=len(y),
                switched=(i != j).sum(),
                early_gain=int(f[gain].sum()),
                early_loss=int(e[loss].sum()),
                late_gain=int((1 - f[gain]).sum()),
                late_loss=int((1 - e[loss]).sum()),
                net=int(c.sum() - b.sum()),
                ref_wins=int(b.sum()),
                wins=int(c.sum()),
            )
            assert (
                res["early_gain"]
                + res["late_gain"]
                - res["early_loss"]
                - res["late_loss"]
                == res["net"]
            )
            # Winner-set size and success timing are retrospective annotations.
            for model in [r, m]:
                if model == "release":
                    continue
                s = d[model + "_stats"]
                res[("before" if model == r else "after") + "_mean_mse"] = (
                    s[:, 0] - s[:, 1]
                ).mean()
                res[("before" if model == r else "after") + "_contrast_mse"] = s[
                    :, 1
                ].mean()
            if r == "release":
                res.update(before_mean_mse="", before_contrast_mse="")
            events.append(res)
write("switch_audit", events)


def validation():
    rows = []
    for k in [0, 1]:
        for i in range(64 * (1 + k), 80 * (1 + k)):
            path = f"{k}_{i:03d}.npz"
            v = dict(np.load(T / "validation_cache" / path))
            with np.load(T.parent / "escape" / "blocks" / path) as u:
                for name in ["ids", "z", "im", "x", "g"]:
                    assert np.array_equal(v[name], u[name])
                assert np.array_equal(v["a"], own(u["a"], k))
                v["prev"] = u["prev"]
                v["h"] = own(u["hit"], k)[:, :, 0] > 0
                v["st"] = own(u["st"].reshape(16, -1, 7), k)
            rows.append(v)
    return {
        key: torch.tensor(
            np.concatenate(
                [
                    (
                        v[key][:, cols]
                        if key in ["p", "t", "a", "st", "y", "h"]
                        else v[key]
                    )
                    for v in rows
                ]
            ),
            dtype=torch.float32,
        )
        for key in ["prev", "z", "im", "a", "p", "t", "y", "h", "st", "g", "x"]
    }


def parts(p):
    return (p.mean(1, keepdim=True), p - p.mean(1, keepdim=True))


@torch.inference_mode()
def swap():
    d = validation()
    y = d["y"].numpy()
    h = d["h"].numpy()
    results = []
    checks = []
    terms = []
    tests = []
    compact = {}
    paths = []
    for idx in range(3):
        seed = 3072 + idx
        old = read("validation", idx)
        assert np.array_equal(old["y"], y) and np.array_equal(old["h"], h)
        latents = []
        readers = []
        for m in ["mse", "effects"]:
            trans, head = torch.load(
                T / f"out/transition_{m}_factor_{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            net = Model()
            net.load_state_dict(trans)
            p = net.eval()(d, torch.arange(len(y)))
            model = Net(inputs(d, "base"))
            model.load_state_dict(head)
            latents.append(parts(p))
            readers.append(model.eval())

        def outputs(p, reader):
            v = reader(inputs({**d, "p": p}, "base")).sigmoid().numpy()
            return v[:, :, 1], v[:, :, 0]

        def combine(e, l):
            return e + (1 - e) * l

        interventions = {}
        for u, v, r in itertools.product(range(2), repeat=3):
            p = latents[u][0] + latents[v][1]
            e, l = outputs(p, readers[r])
            interventions[u, v, r] = combine(e, l)
            if u == v == r:
                m = ["mse", "effects"][r]
                archived = old[m + "_factor"]
                chosen = interventions[u, v, r].argmax(1)
                mismatch = chosen != archived.argmax(1)
                err = abs(interventions[u, v, r] - archived).max()
                print(
                    seed, m, "choice mismatches", mismatch.sum(), "max difference", err
                )
                assert not mismatch.any() and err < 1e-4
                checks.append(
                    dict(seed=seed, method=m, max_error=err, mismatches=mismatch.sum())
                )
        # Orthogonal projection of a complete latent change onto zero-mean, zero-reference changes.
        x = sum(latents[0])
        correction = sum(latents[1]) - x
        a = correction[:, 1:] - correction[:, 1:].mean(1, keepdim=True)
        projected = torch.cat([torch.zeros_like(x[:, :1]), a], 1)
        assert projected.mean(1).abs().max() < 1e-6
        checkscores = dict(
            base=interventions[0, 0, 0],
            all=interventions[1, 1, 1],
            contrast=interventions[0, 1, 0],
            anchored=combine(*outputs(x + projected, readers[0])),
            reader=interventions[0, 0, 1],
        )
        assert np.allclose(
            checkscores["base"][:, 0], checkscores["anchored"][:, 0], atol=1e-6
        )
        residual = d["t"] - x
        protected = residual[:, 1:] - residual[:, 1:].mean(1, keepdim=True)
        protected = torch.cat([torch.zeros_like(residual[:, :1]), protected], 1)
        for kind, direction in [
            ("full", residual),
            ("contrast", parts(residual)[1]),
            ("protected", protected),
        ]:
            cand = [checkscores["base"]]
            for scale in [0.25, 0.5, 0.75, 1.0]:
                shifted = x + scale * direction
                assert (
                    (shifted - d["t"]).square().mean((1, 2))
                    <= (x - d["t"]).square().mean((1, 2)) + 1e-6
                ).all()
                cand.append(combine(*outputs(shifted, readers[0])))
            ids = np.stack([z.argmax(1) for z in cand])
            compact[f"{seed}_oracle_{kind}"] = ids
            for domain, sl in [("native", slice(256)), ("paired", slice(256, None))]:
                wins = y[sl][np.arange(len(y[sl])), ids[:, sl]]
                for rule, v in [
                    ("none", wins[0]),
                    ("quarter", wins[1]),
                    ("half", wins[2]),
                    ("three_quarters", wins[3]),
                    ("full", wins[4]),
                    ("best_per_row", wins.max(0)),
                ]:
                    paths.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            path=kind,
                            rule=rule,
                            n=len(v),
                            wins=int(v.sum()),
                            rescue=int((v > wins[0]).sum()),
                            harm=int((v < wins[0]).sum()),
                            vs_release=int((v - y[sl, 0]).sum()),
                        )
                    )
        compact["labels"] = y
        for name, s in checkscores.items():
            compact[f"{seed}_{name}"] = s.argmax(1)
            for domain, sl in [("native", slice(256)), ("paired", slice(256, None))]:
                rows = np.arange(len(y[sl]))
                i = checkscores["base"][sl].argmax(1)
                j = s[sl].argmax(1)
                b = y[sl][rows, i]
                v = y[sl][rows, j]
                r = y[sl][:, 0]
                tests.append(
                    dict(
                        seed=seed,
                        domain=domain,
                        method=name,
                        success=v.mean(),
                        switches=int((i != j).sum()),
                        rescues=int((v > b).sum()),
                        harms=int((v < b).sum()),
                        vs_release=int((v - r).sum()),
                        lost_release=int((v < r).sum()),
                    )
                )
        # Split full predictions between the learned early and late heads
        a, b = [outputs(sum(p), r) for p, r in zip(latents, readers)]
        heads = {
            (u, v): combine([a, b][u][0], [a, b][v][1])
            for u, v in itertools.product(range(2), repeat=2)
        }
        for name, scores in [("transition", interventions), ("heads", heads)]:
            for domain, sl in [("native", slice(256)), ("paired", slice(256, None))]:
                wins = {}
                for bits, s in scores.items():
                    i = s[sl].argmax(1)
                    t = np.arange(len(i))
                    w = y[sl][t, i]
                    wins[bits] = w
                    results.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            experiment=name,
                            mask="m" + "".join(map(str, bits)),
                            n=len(i),
                            success=w.mean(),
                            wins=int(w.sum()),
                            early=int(h[sl][t, i].sum()),
                        )
                    )
                labels = (
                    ["mean", "contrast", "reader"]
                    if name == "transition"
                    else ["early_head", "late_head"]
                )
                n = len(labels)
                total = np.zeros_like(w)
                for i, label in enumerate(labels):
                    delta = np.zeros_like(w)
                    for key in wins:
                        if key[i]:
                            continue
                        pk = tuple((1 if k == i else b) for k, b in enumerate(key))
                        delta += (wins[pk] - wins[key]) / (
                            n * math.comb(n - 1, sum(key))
                        )
                    total += delta
                    terms.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            experiment=name,
                            component=label,
                            pp=100 * delta.mean(),
                            net=delta.sum(),
                        )
                    )
                assert np.allclose(total, wins[(1,) * n] - wins[(0,) * n], atol=5e-7)
    write("endpoint_paths", paths)
    write("projection_check", tests)
    np.savez_compressed(H / "projection_choices.npz", **compact)
    (H / "validation_cache.sha256").write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n"
            for p in sorted((T / "validation_cache").glob("*.npz"))
        )
    )
    write("swap_checks", checks)
    write("swap_cells", results)
    write("swap_attribution", terms)
    for domain in ["native", "paired"]:
        print(
            domain,
            {
                k: round(
                    np.mean(
                        [
                            a["pp"]
                            for a in terms
                            if a["component"] == k and a["domain"] == domain
                        ]
                    ),
                    4,
                )
                for k in ["mean", "contrast", "reader", "early_head", "late_head"]
            },
        )


if __name__ == "__main__":
    swap()
