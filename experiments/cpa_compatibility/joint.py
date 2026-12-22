"""Scene-level joint upper bounds with exhaustive successful witness pairs."""

from oracle import np, D, Y, sys, margin, radius, eps, csv


def bound(s):
    m = np.load(D / f"{s}_factors.npz")
    f, z, c, r, psi = [m[k].astype(float) for k in ["f", "z", "C", "m", "psi"]]
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    P = np.eye(192) - np.linalg.pinv(c) @ c
    v = r[:, :, 1:] @ P
    base = r[:, None, :, 0] + z @ r[:, :, 1:].transpose(0, 2, 1)
    eligible = np.array(
        [
            int(x["feasible_1_no_0_unresolved_minus1"])
            for x in csv.DictReader(open(D / f"oracle{s}.csv"))
            if x["feature"] == "h"
        ],
        bool,
    )
    ids = []
    off = []
    vec = []
    ix, hi, aa, bb = [m[k] for k in ["ix", "h_hi", "a", "b"]]
    for i in np.flatnonzero(eligible):
        K = np.kron(f[i] @ f[i].T, v[i] @ v[i].T)
        neg = np.where(~Y[i].ravel())[0]
        pose = neg // 32
        for j in np.where((ix == i) & (hi >= margin - eps))[0]:
            pos = np.where(pose == 0, aa[j], 32 + bb[j])
            a = K[np.ix_(pos, neg)]
            G = K[np.ix_(neg, neg)] + K[np.ix_(pos, pos)] - a - a.T
            d = base[i].ravel()[pos] - base[i].ravel()[neg]
            # Any simplex vector gives a valid exclusion. Retain all uncertain witnesses.
            lam = np.zeros(len(d))
            lam[(d + radius * np.sqrt(G.diagonal().clip(0))).argmin()] = 1
            for t in range(64):
                q = G @ lam
                n = max(q @ lam, 1e-28) ** 0.5
                upper = d @ lam + radius * n
                if upper < margin - eps:
                    break
                u = d + radius * q / n
                if upper - u.min() < 1e-6:
                    break
                if t < 63:
                    idx = u.argmin()
                    step = 2 / (t + 3)
                    lam *= 1 - step
                    lam[idx] += step
            if upper < margin - eps:
                continue
            assert abs(lam.sum() - 1) < 1.0e-10
            read = v[i, pos % 32] - v[i, neg % 32]
            b = np.stack([lam[pose == p] @ read[pose == p] for p in [0, 1]])
            ids.append(i)
            off.append(d @ lam)
            vec.append(b)
    ids = np.array(ids)
    vec = np.array(vec)
    off = np.array(off)
    assert np.array_equal(np.unique(ids), np.flatnonzero(eligible))
    gram = sum(
        (f[ids, p] @ f[ids, q].T) * (vec[:, p] @ vec[:, q].T)
        for p in [0, 1]
        for q in [0, 1]
    )
    diag = gram.diagonal()
    rows = []
    for name in ["global", "context"]:
        cross = (
            gram
            if name == "global"
            else np.maximum(gram, gram * (psi[ids] @ psi[ids].T))
        )
        upper = np.full_like(gram, np.inf)
        for t in np.linspace(0.05, 0.95, 19):
            norm = np.sqrt(
                (
                    diag[:, None] * t**2
                    + diag[None, :] * (1 - t) ** 2
                    + 2 * t * (1 - t) * cross
                ).clip(0)
            )
            upper = np.minimum(
                upper, t * off[:, None] + (1 - t) * off[None, :] + radius * norm
            )
        valid = np.unique(ids)
        u = np.full((128, 128), -np.inf)
        np.maximum.at(u, (ids[:, None], ids[None, :]), upper)
        graph = (u < margin - eps) & eligible[:, None] & eligible[None, :]
        assert not graph.diagonal().any()
        degree = graph.sum(1)
        x, y = np.nonzero(np.triu(graph, 1))
        used = set()
        edges = []
        for t in np.argsort(degree[x] + degree[y], kind="stable"):
            if x[t] in used or y[t] in used:
                continue
            edges.append([int(x[t]), int(y[t]), float(u[x[t], y[t]])])
            used.update([x[t], y[t]])
        # Color the compatibility graph. A color class is pairwise incompatible.
        rng = np.random.default_rng(2537)
        best = [[int(a)] for a in valid]
        for _ in range(96):
            cliques = []
            for a in rng.permutation(valid):
                for cl in cliques:
                    if graph[a, cl].all():
                        cl.append(int(a))
                        break
                else:
                    cliques.append([int(a)])
            if len(cliques) < len(best):
                best = cliques
        assert sorted(sum(best, [])) == list(valid)
        for cl in best:
            assert graph[np.ix_(cl, cl)].sum() == len(cl) * (len(cl) - 1)
        rows.append(
            [
                s,
                name,
                int(eligible.sum()),
                len(ids),
                len(x),
                len(edges),
                int(eligible.sum() - len(edges)),
                len(best),
            ]
        )
        import json

        (D / f"cover{s}_{name}.json").write_text(json.dumps(best))
        import json

        (D / f"matching{s}_{name}.json").write_text(json.dumps(edges))
    print(rows)
    with open(D / f"joint{s}.csv", "w") as file:
        file.write("seed,method,individual,witnesses,edges,matching,ceiling,cover\n")
        csv.writer(file, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    bound(int(sys.argv[1]))
