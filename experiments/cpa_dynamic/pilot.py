"""Matched visual development trials. Never use evaluation outcomes in accept()."""

import time, json
from .common import *
from .targets import Targets
from .update import Candidate
from .certificate import choose, design, evaluate, history
from mh_peira_svreg.dynamic import estimate_guard, audit


def equal(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if torch.is_tensor(x):
        return torch.equal(x, y)
    if isinstance(x, np.ndarray):
        return np.array_equal(x, y)
    return x == y


def rollback(r, parent):
    def replay():
        r.restore(parent)
        r.supervise = False
        r.update(monitor=True)
        tmp = R / f"{r.seed}_restore.pt"
        r.save(tmp)
        return torch.load(tmp, map_location="cpu", weights_only=False)

    x = replay()
    # Deliberately modify all mutable states before repeating from disk.
    r.supervise = True
    r.weights["D"] = np.eye(4) * 0.1
    r.branch("D")
    r.update(monitor=True)
    y = replay()
    ok = {k: equal(v, y[k]) for k, v in x.items()}
    assert all(ok.values()), ok
    return ok


def accept(c, h, b):
    diff = {k: estimate_guard(c[k], b[k]) for k in ["object", "pusher"]}
    diff["action"] = estimate_guard(c["action"], h["action"])
    return dict(
        diff=diff,
        protected=all(diff[k]["mean"] <= 0.05 for k in ["object", "pusher"]),
        improved=diff["action"]["mean"] < 0,
        strict=False,
    )


def setup(s, stage):
    assert s in DEV
    b, parts, eligible = start(s, stage)
    r = Candidate(b, s)
    g = np.random.default_rng(s)
    r.order = np.r_[g.permutation(eligible), g.permutation(eligible)][: len(b.starts)]
    r.targets = Targets(s)
    return r


def path(s, name):
    return R / f"{s}_{name}.pt"


def run(s):
    t = time.monotonic()
    r = setup(s, "pilot")
    meta = read(T / f"{s}_fork.json")
    assert meta["order"] == hashlib.sha256(r.order.tobytes()).hexdigest()
    assert meta["sha"] == sha(path(s, "fork"))
    bank = probes.prepare(r.b)
    alt = (*bank[:4], dict(np.load(R / "new_sweeps.npz")))
    if "--resume-block2" in sys.argv:
        report = read(T / f"{s}_pilot.json")
        assert len(report["blocks"]) == 1 and "end" in report["blocks"][0]
        record = report["trials"]
        assert all(sha(path(s, k)) == v["sha"] for k, v in record.items())
        logs = read(T / f"{s}_updates.json")
        saved = dict(np.load(T / f"{s}_risks.npz"))
        risks = {
            k: {q: saved[k + "_" + q] for q in row["risk"]} for k, row in record.items()
        }
        report["resumed"] = True
        t -= report["seconds"]
    else:
        risks = {}
        report = dict(
            seed=s,
            rollback=rollback(r, path(s, "fork")),
            trials={},
            blocks=[],
            pass_pilot=False,
        )
        record = report["trials"]
        logs = {}

    def save():
        report.update(
            seconds=time.monotonic() - t, peak=torch.cuda.max_memory_allocated()
        )
        json.dumps(report, allow_nan=False)
        atomic_json(T / f"{s}_pilot.json", report)
        atomic_json(T / f"{s}_updates.json", logs)
        np.savez_compressed(
            T / f"{s}_risks.npz",
            **{k + "_" + q: v for k, a in risks.items() for q, v in a.items()},
        )

    def measure(name, **kwargs):
        risks[name] = r.targets.risks(r)
        assert all(np.isfinite(a).all() for a in risks[name].values())
        record[name] = dict(
            step=r.i,
            sha=sha(path(s, name)),
            risk={k: float(a.mean()) for k, a in risks[name].items()},
            physical=probes.measure(r, bank),
            shifted=probes.measure(r, alt),
            **kwargs,
        )
        print(s, name, record[name]["risk"], flush=True)
        save()

    r.restore(path(s, "fork"))
    assert r.i == 2304
    if "fork" not in record:
        measure("fork")
    active = {"HP": "fork", "C": "fork", "S": "fork", "R": "fork"}
    prior = {}
    global_h = "fork"
    if report["blocks"]:
        prev = report["blocks"][0]
        active = prev["end"].copy()
        global_h = prev["global"]
        for k, method in [("C", "dynamic"), ("S", "spectral")]:
            if prev["choices"][k]["accepted"]:
                prior[method] = (active[k], np.array(record[active[k]]["mask"]))
    for j in range(len(report["blocks"]) + 1, 3):
        block = {
            "parents": active.copy(),
            "design": {},
            "choices": {},
            "local": {},
            "proposals": {},
        }
        report["blocks"].append(block)
        cache = {}

        # Only alias computations when the initial checkpoint, loss and EMA reset match.
        def trial(k, parent, m=None, supervise=False, continuous=False):
            if m is None:
                m = np.zeros((4, 4))
            key = (parent, m.tobytes(), supervise, continuous)
            if key in cache:
                return cache[key]
            name = f"{k}{j}"
            assert name not in record
            r.restore(path(s, parent))
            assert r.i == 2304 + (j - 1) * 128
            r.supervise = supervise
            if continuous:
                assert r.k == "H" and not supervise and not m.any()
            elif m.any():
                r.weights["D"] = m
                r.branch("D")
            else:
                r.branch("H")
            print("start", s, name, parent, np.trace(m), flush=True)
            then = time.monotonic()
            r.run(r.i + 128)
            seconds = time.monotonic() - then
            r.save(path(s, name))
            logs[name] = r.logs[-128:]
            delta = [v.get("clip_delta", 0) for v in logs[name]]
            drift = {}
            if m.any():
                z, u = r.targets.moments(r)
                fit, chk, sup = design(z, u)
                drift = evaluate(m, fit, chk, sup)
            measure(
                name,
                parent=parent,
                supervise=supervise,
                continuous=continuous,
                seconds=seconds,
                delta=float(np.mean(delta)),
                mask=m.tolist(),
                end_audit=drift,
            )
            cache[key] = name
            return name

        for p in sorted(set(active.values())):
            r.restore(path(s, p))
            z, u = r.targets.moments(r)
            np.savez_compressed(R / f"{s}_{p}_moments.npz", z=z, u=u)
            before, _ = choose(z, u, {q: v for q, (pp, v) in prior.items() if pp == p})
            block["design"][p] = before
            print(
                "design",
                s,
                p,
                [
                    (k, d["certified"], d["check"]["margin"], d["check"]["leak"])
                    for k, d in before["methods"].items()
                ],
                flush=True,
            )
        save()
        global_h = trial("H", global_h, continuous=True)
        block["global"] = global_h

        def matrix(k, method):
            d = block["design"][active[k]]["methods"].get(method)
            return np.array(d["M"]) if d else np.zeros((4, 4))

        rm = matrix("R", "refresh")
        for k, method in [("HP", None), ("C", "dynamic"), ("S", "spectral")]:
            p = active[k]
            local = trial("L" + k, p)
            block["local"][k] = local
            design_row = block["design"][p]
            m = matrix(k, method)
            mask_ok = method is None or (
                design_row["methods"].get(method, {}).get("certified", False)
                and float(m.trace()) > 1e-6
            )
            proposal = trial(k, p, m, True)
            block["proposals"][k] = proposal
            g = accept(risks[proposal], risks[local], risks[global_h])
            local_ok = accept(risks[local], risks[local], risks[global_h])["protected"]
            approved = bool(mask_ok and g["improved"] and g["protected"])
            chosen = proposal if approved else (local if local_ok else global_h)
            if approved and method:
                prior[method] = (chosen, m)
            elif method:
                prior.pop(method, None)
            distinct = bool(
                method
                and design_row.get("distance", 0) > 1e-6
                and record[proposal]["delta"] > 1e-8
            )
            block["choices"][k] = dict(
                **g,
                mask_ok=bool(mask_ok),
                accepted=approved,
                local_ok=local_ok,
                chosen=chosen,
                distinct=distinct,
            )
            active[k] = chosen
            # Verify that a rejected trial restores the complete chosen state.
            r.restore(path(s, chosen))
            assert (
                r.i == 2304 + 128 * j and sha(path(s, chosen)) == record[chosen]["sha"]
            )
            print("decision", s, j, k, block["choices"][k], flush=True)
            if k == "C":
                block["without_supervision"] = trial("CA", p, m)
            save()
        active["R"] = trial("R", active["R"], rm)
        block["proposals"]["R"] = active["R"]
        block["end"] = active.copy()
        save()
    report["pass_pilot"] = any(
        b["choices"]["C"]["accepted"] and b["choices"]["C"]["distinct"]
        for b in report["blocks"]
    )
    report["complete"] = True
    save()
    print("complete", s, report["pass_pilot"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
