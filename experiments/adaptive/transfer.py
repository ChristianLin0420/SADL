"""Paired GPU training and common-future decision replay."""

from experiments.direction.train import (
    np,
    torch,
    pd,
    json,
    time,
    Path,
    simulate,
    radii,
    receipt,
    EnsembleWorldModel,
    _clip_independently,
    SVRegLoss,
    MatrixH1,
    retract,
    action_history,
)
from experiments.direction.replay import rollout, tasks, natural
from experiments.use.env import radius_for
from mh_peira_svreg.adaptive import polar, teacher, fit_switch, score, branches
import sys

E = Path("docs/mh_peira/conditional/adaptive/evidence")
methods = "free fixed pooled adaptive direct".split()
steps = 800


def design(s, r, k):
    gen = lambda o, n: simulate(s, "scarce", r, o, n)
    d = gen(501, 128)
    x = d["observations"][:, 1:].reshape(-1, 32).astype(float)
    a = np.linalg.qr(x.T @ d["actions"].reshape(-1, 2))[0]
    off = np.eye(32) - a @ a.T
    comp = np.linalg.eigh(off @ x.T @ x @ off)[1][:, -(k - 2) :]
    init = np.c_[a, comp].T
    cal = gen(602, 512)
    ts = [
        teacher(cal["observations"][:n], cal["actions"][:n])
        for n in (128, 256, 384, 512)
    ]
    q = ts[-1][0]
    arm = polar(ts[-1][1])
    rest = (np.eye(32) - arm @ arm.T) @ q
    rest = np.linalg.svd(rest, full_matrices=False)[0][:, :2]
    base = np.c_[arm, rest]
    if k > 4:
        rem = comp - base @ (base.T @ comp)
        base = np.c_[base, np.linalg.svd(rem, full_matrices=False)[0][:, : k - 4]]
    return init, [polar(j).T for _, j in ts], base[:, :k].T, gen, cal


def group(seeds, rad, k, folder, rows):
    labels = methods
    count = len(labels)
    anchors = []
    init = []
    ds = []
    probe = []
    teachers = []
    for s, r in zip(seeds, rad):
        v, ts, base, gen, cal = design(s, r, k)
        for key in labels:
            init.append(base if key == "direct" else v)
            anchors.append(
                [v[:2]] * 4
                if key == "fixed"
                else ts if key == "adaptive" else [ts[-1]] * 4
            )
        teachers.append(ts)
        folds = [gen(o, 256) for o in (508, 509)]
        ds.append(
            dict(
                train={
                    key: np.concatenate([f[key] for f in folds])
                    for key in ["observations", "actions"]
                }
                | {"mixing": folds[0]["mixing"]}
            )
        )
        probe.append(
            [
                (
                    d["observations"].reshape(-1, 32).astype(float),
                    d["states"].reshape(-1, 8)[:, :4].astype(float),
                )
                for d in (gen(510, 64), gen(511, 64))
            ]
        )
    ten = lambda v: torch.as_tensor(np.asarray(v), device="cuda", dtype=torch.float32)
    model = EnsembleWorldModel(
        [d for d in ds for _ in labels], np.repeat(seeds, count).tolist(), k, "biased"
    ).cuda()
    idx = lambda key: torch.arange(labels.index(key), len(init), count, device="cuda")
    anchor_batch = ten(anchors)
    startw = ten(init)
    with torch.no_grad():
        model.encoder.copy_(startw)
        model.encoder[idx("pooled")] = retract(
            startw[idx("pooled")], anchor_batch[idx("pooled"), 0]
        )
        model.encoder[idx("adaptive")] = retract(
            startw[idx("adaptive")], anchor_batch[idx("adaptive"), 0]
        )
    fixed = idx("fixed")
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    sv = SVRegLoss(64)
    peira = MatrixH1(k, ten(np.zeros((len(init), 20, 20))), steps).cuda()
    obs, act = [
        ten([d["train"][key] for d in ds]) for key in ("observations", "actions")
    ]
    rng = [np.random.default_rng(s + 88000) for s in seeds]
    index = torch.arange(len(seeds), device="cuda")[:, None, None]
    draw = lambda fn: torch.tensor(np.stack([fn(r) for r in rng]), device="cuda")
    ep = draw(lambda r: r.integers(512, size=(steps, 24, 1)))
    start = draw(lambda r: r.integers(103, size=(steps, 24, 1)))
    dirs = torch.nn.functional.normalize(
        draw(lambda r: r.normal(size=(steps, k, 64))).float(), dim=2
    )
    clock = torch.arange(27, device="cuda")
    repeat = lambda x: x.repeat_interleave(count, 0)
    for step in range(steps + 1):
        if step in (0, 100, 200, 400, 800):
            weights = model.encoder.detach().cpu().numpy().astype(float)
            for i, s in enumerate(seeds):
                (x, y), (a, b) = probe[i]
                for key, w in zip(labels, weights[i * count :]):
                    reg = np.linalg.lstsq(
                        np.c_[x @ w.T, np.ones(len(x))], y, rcond=None
                    )[0]
                    score = 1 - ((np.c_[a @ w.T, np.ones(len(a))] @ reg - b) ** 2).mean(
                        0
                    ) / b.var(0)
                    rows.append(
                        dict(
                            seed=s,
                            k=k,
                            method=key,
                            step=step,
                            arm=score[:2].mean(),
                            obj=score[2:].mean(),
                            cond=np.linalg.cond(w),
                            anchor_drift=np.linalg.norm(w[:2] - init[i * count][:2]),
                            min_sv=np.linalg.svd(w, compute_uv=False).min(),
                        )
                    )
        if step == steps:
            break
        e, t = ep[:, step], start[:, step] + clock
        z = model.encode(repeat(obs[index, e, t[:, :, 10:]]))
        cmd = repeat(act[index, e, t[:, :, :-1]])
        loss = (model.predict(z, cmd[:, :, 10:]) - z[:, :, 1:]).square().mean((1, 2, 3))
        loss += sv(z, directions=repeat(dirs[:, step]))
        loss += 0.1 * peira(z, action_history(cmd, 10))

        if not torch.isfinite(loss).all():
            raise ArithmeticError(step)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        _clip_independently(model)
        opt.step()
        with torch.no_grad():
            w = model.encoder
            w[fixed] = retract(w[fixed], startw[fixed, :2])
            w[idx("direct")] = startw[idx("direct")]
            for key in ["pooled", "adaptive"]:
                ii = idx(key)
                anchor = anchor_batch[ii, step // 200]
                # Preserve response function. Leave the entire span free inside tolerance.
                p = torch.linalg.qr(w[ii].mT).Q
                res = anchor - (anchor @ p) @ p.mT
                fix = res.norm(dim=(1, 2)) > 0.04
                cand = retract(w[ii], anchor)
                w[ii] = torch.where(fix[:, None, None], cand, w[ii])
                if fix.any():
                    # Restart stale optimizer/EMA entries on repair.
                    for par in model.parameters():
                        for field in ("exp_avg", "exp_avg_sq"):
                            opt.state[par][field][ii[fix]] = 0
                    for buf in [peira.sigma, peira.noise]:
                        buf[:, ii[fix]] = 0
            if not torch.isfinite(w).all():
                raise FloatingPointError(step)
    for i, s in enumerate(seeds):
        arr = {
            key: v.detach().cpu().numpy()[i * count : (i + 1) * count]
            for key, v in model.named_parameters()
        }
        np.savez_compressed(
            folder / f"{k}_{s}.npz", **arr, teachers=teachers[i], labels=labels
        )


def evaluate(s, r, folder, old, records, supervised=True):
    weights = dict(np.load(folder / f"4_{s}.npz"))
    cal = simulate(s, "scarce", r, 512, 256)
    heads = [
        fit_switch(cal["observations"], cal["actions"], w.astype(float))
        for w in weights["encoder"]
    ]
    np.savez_compressed(
        folder / f"heads_{s}.npz", **{key: [p[key] for p in heads] for key in heads[0]}
    )
    if supervised:
        from experiments.direction.probe import fit

        probe = fit(s, r, torch.as_tensor(weights["encoder"], device="cuda"))
    ix = np.arange(96)
    norm = lambda x: np.linalg.norm(x, axis=-1)
    for panel, o in [("balanced", 318), ("natural", 320)]:
        x, start, gs, goal, u, y, M, paths = (
            natural(s, r) if o == 320 else tasks(s, "scarce", r, o)
        )
        pairs = np.broadcast_to([0, 1], (2, 96, 2))
        if s in range(11200, 11216):
            a = old[(old.seed == s) & (old.panel == panel) & (old.model == "C10")]
            pairs = np.stack(
                [
                    np.stack(
                        [
                            a[a.method == m].sort_values("task")[j]
                            for m in ["whole", "paired"]
                        ],
                        -1,
                    )
                    for j in ["action", "opposite"]
                ]
            )
        real = norm(y[None, ..., 2:4] - gs[:, :, None, 2:4])
        arm = norm(y[..., :2] - start[:, None, :2])
        yy = paths(np.random.default_rng(s + o * 1000000 + 500000000), 128)
        phys = norm(yy[..., 2:4] - gs[0, None, :, None, 2:4]).mean(0)
        if supervised:
            diag = np.stack([probe(x, g, u) for g in goal], axis=1)
        ref = {
            k: v[1].astype(float)
            for k, v in weights.items()
            if k not in ("labels", "teachers")
        }
        reference = norm(
            rollout(ref, x, u, False)[None] - (goal @ ref["encoder"].T)[:, :, None]
        )
        qa = weights["teachers"][-1].T
        zcal = cal["observations"].astype(float) @ qa
        dyn = np.linalg.lstsq(
            np.concatenate([zcal[:, :-1], cal["actions"]], -1).reshape(-1, 4),
            zcal[:, 1:].reshape(-1, 2),
            rcond=None,
        )[0]
        est = x[:, None] @ qa
        for command in u.transpose(2, 0, 1, 3):
            est = est @ dyn[:2] + command @ dyn[2:]
        move = norm(est - x[:, None] @ qa)
        for j, name in enumerate(methods):
            w = {
                k: v[j].astype(float)
                for k, v in weights.items()
                if k not in ("labels", "teachers")
            }
            end = rollout(w, x, u, False)
            scores = {"native": norm(end[None] - (goal @ w["encoder"].T)[:, :, None])}
            if supervised:
                scores["supervised"] = diag[j]
            par = heads[j]
            for kind in ["switch", "constant"]:
                z, p = branches(par, x, u, kind == "constant")
                scores[kind] = score(par, x, goal, z, p)
                if kind == "switch":
                    scores["unpriced"] = score(par, x, goal, z, p, 0.0)
            if folder.name == "confirm":
                scores["capped"] = scores["unpriced"]
            for kind, sc in scores.items():
                for bank, allowed in [
                    ("pair", pairs),
                    ("full", np.broadcast_to(np.arange(32), sc.shape)),
                ]:
                    cost = np.take_along_axis(sc, allowed, -1)
                    if kind == "capped":
                        pred = np.take_along_axis(move[None], allowed, -1)
                        refix = np.take_along_axis(reference, allowed, -1).argmin(-1)
                        limit = np.take_along_axis(pred, refix[..., None], -1)
                        cost = np.where(pred <= limit, cost, np.inf)
                        assert np.isfinite(cost.min(-1)).all()
                    best = cost.argmin(-1)
                    c, mirror = np.take_along_axis(allowed, best[..., None], -1)[..., 0]
                    dist = real[0, ix, c]
                    records.append(
                        pd.DataFrame(
                            dict(
                                seed=s,
                                method=name,
                                head=kind,
                                panel=panel,
                                bank=bank,
                                task=ix,
                                choice=c,
                                opposite=mirror,
                                regret=dist - real[0].min(1),
                                expected=phys[ix, c] - phys.min(1),
                                travel=arm[ix, c],
                                hit=dist <= 0.2,
                                avoidable=dist
                                - np.take_along_axis(real[0], allowed[0], 1).min(1),
                                mirror=0.5
                                * (
                                    real[0, ix, mirror]
                                    - dist
                                    + real[1, ix, c]
                                    - real[1, ix, mirror]
                                ),
                                mass=par["mass"],
                                gain=par["gain"],
                            )
                        )
                    )


def run(phase):
    f = E / phase
    f.mkdir(parents=True, exist_ok=True)
    (f / "device.json").write_text(json.dumps(receipt(), indent=2))
    seeds = (
        list(range(11200, 11216))
        if phase == "dev"
        else (
            list(range(18000, 18008))
            if phase == "pilot"
            else list(
                range(18100, 18100 + json.loads((E / "size.json").read_text())["n"])
            )
        )
    )
    rs = list(radii) if phase == "dev" else [radius_for(s, "scarce") for s in seeds]
    pd.DataFrame(dict(seed=seeds, radius=rs)).to_csv(f / "radii.csv", index=False)
    old = pd.read_csv(E.parents[1] / "budget/evidence/new/choices.csv.gz")
    rows = []
    out = []
    tic = time.time()
    for k in ([4, 3, 6] if phase == "dev" else [4]):
        for i in range(0, len(seeds), 8):
            group(seeds[i : i + 8], rs[i : i + 8], k, f, rows)
            pd.DataFrame(rows).to_csv(f / "learning.csv", index=False)
            print("fit", k, i, time.time() - tic, flush=True)
    for s, r in zip(seeds, rs):
        evaluate(s, r, f, old, out)
        print("score", s, time.time() - tic, flush=True)
    pd.concat(out).to_csv(f / "choices.csv.gz", index=False)
    (f / "timing.json").write_text(
        json.dumps(
            dict(seconds=time.time() - tic, peak=torch.cuda.max_memory_allocated())
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
