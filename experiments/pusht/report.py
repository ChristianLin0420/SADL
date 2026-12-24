"""Post-freeze evaluation. Keep every seed and resample episodes jointly."""

import csv
import hashlib
import json

import hydra
import numpy as np
import torch

from train_mixed import atomic_json
from mh_peira_svreg.gpu_isolation import verify_gpu1
from .data import Bank, ROOT
from .design import SEEDS, classify, digest, paired, read, recovery
from .plan import evaluate
from .probe import features, probe, route_metrics, routes

ARMS = ("parent", "A", "B", "C")


def measure_routes(model, scripted):
    """A constant on distinct inputs has zero sensitivity and undefined jaggedness."""
    metrics = {}
    for name, (images, states) in scripted.items():
        if len({hashlib.sha256(frame.tobytes()).digest() for frame in images}) != len(
            states
        ):
            raise ValueError("duplicate rendered poses")
        try:
            metrics.update(route_metrics(model, {name: (images, states)}))
        except ValueError as err:
            if str(err) != "degenerate route":
                raise
            z, h = features(model, images)
            if not np.isfinite(z).all() or not np.all(z == z[0]):
                raise
            metrics.update(
                {
                    name + "_jag": None,
                    name + "_length": 0.0,
                    name + "_steps": [0.0] * (len(images) - 1),
                    name + "_chord": 0.0,
                    name + "_constant_encoder": bool(np.all(h == h[0])),
                }
            )
    return metrics


def bootstrap_block(raw, treatment):
    target = raw["3072_A"]["target"][:, :, 2:4]
    errors = []
    for seed in SEEDS:
        a, b = [raw[f"{seed}_{arm}"] for arm in ("A", treatment)]
        for r in (a, b):
            np.testing.assert_array_equal(raw["3072_A"]["episode"], r["episode"])
            np.testing.assert_array_equal(target, r["target"][:, :, 2:4])
        errors.append(
            (
                (a["pred"][:, :, 2:4] - target) ** 2
                - (b["pred"][:, :, 2:4] - target) ** 2
            ).sum(1)
        )
    diff = np.mean(errors, 0)
    sums, squares = target.sum(1), (target**2).sum(1)

    def resample(idx):
        den = squares[idx].sum(1) - sums[idx].sum(1) ** 2 / (idx.shape[1] * 8)
        return (diff[idx].sum(1) / den).mean(1)

    rng = np.random.default_rng(24680)
    n = len(target)
    draws = np.concatenate([resample(rng.integers(0, n, (100, n))) for _ in range(100)])
    return dict(
        mean=float(resample(np.arange(n)[None])[0]),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


def compare(rows, cem, raw, treatment):
    def metric(arm, key):
        return np.array([rows[f"{s}_{arm}"][key] for s in SEEDS], float)

    def success(arm):
        return np.array(
            [[r["success"] for r in cem[f"{s}_{arm}"]["rows"]] for s in SEEDS], int
        )

    a, b = success("A"), success(treatment)
    result = dict(
        planning=paired(b, a),
        wins=int((b > a).sum()),
        losses=int((b < a).sum()),
        ties=int((b == a).sum()),
        block_ci=bootstrap_block(raw, treatment),
    )
    for key in (
        "block",
        "agent",
        "incremental",
        "rank",
        "angle_error",
        "xy_error",
        "agent_jag",
        "block_jag",
    ):
        baseline, treated = metric("A", key), metric(treatment, key)
        if key.endswith("_jag") and not np.isfinite([baseline, treated]).all():
            result[key] = dict(
                delta=None,
                relative=None,
                by_seed=[
                    float(y - x) if np.isfinite([x, y]).all() else None
                    for x, y in zip(baseline, treated)
                ],
            )
            continue
        result[key] = dict(
            delta=float((treated - baseline).mean()),
            by_seed=(treated - baseline).tolist(),
        )
        if key.endswith("_jag"):
            result[key]["relative"] = float(treated.mean() / baseline.mean() - 1)
    np.testing.assert_allclose(
        result["block_ci"]["mean"], result["block"]["delta"], atol=1e-9
    )
    return result


def screens(b):
    return dict(
        block=b["block"]["delta"] >= 0.05,
        positive=sum(v > 0 for v in b["block"]["by_seed"]) >= 2,
        conditional=b["incremental"]["delta"] > 0,
        agent=b["agent"]["delta"] >= -0.02,
        planning=b["planning"]["mean"] >= -0.05,
        block_route=b["block_jag"]["relative"] is not None
        and b["block_jag"]["relative"] <= 0.10,
        agent_route=b["agent_jag"]["relative"] is not None
        and b["agent_jag"]["relative"] <= 0.10,
    )


def audit():
    from .run import source

    frozen = read(ROOT / "freeze.json")
    expected = frozen["source"].copy()
    if frozen["code"] == "c03854c863643e9f78ae6a8babc3febd8054d8ac":
        fix = read("docs/mh_peira/GATE2A_REPORT_FIX.json")
        filename = "experiments/pusht/report.py"
        if expected[filename] != fix["original"]:
            raise ValueError("unexpected original reporting code")
        expected[filename] = fix["corrected"]
    if expected != source() or frozen["manifest"] != digest(ROOT / "data.json"):
        raise ValueError("changed code or data contract")
    parents, finals = read(ROOT / "parents.json"), read(ROOT / "finals.json")
    if set(finals) != {f"{s}_{a}" for s in SEEDS for a in "ABC"}:
        raise ValueError("incomplete final bank")
    records = {}
    for s in SEEDS:
        parent = ROOT / f"{s}_parent"
        curve = read(parent / "curve.json")
        if classify(curve) != parents[str(s)]["status"]:
            raise ValueError("classification mismatch")
        for a in ARMS:
            key = f"{s}_{a}"
            path = ROOT / key
            meta = parents[str(s)] if a == "parent" else finals[key]
            export = path / "exports/pusht/weights_epoch_1.pt"
            if (
                digest(path / "last.pt") != meta["sha"]
                or digest(path / "curve.json") != meta["curve"]
            ):
                raise ValueError(key)
            if a != "parent" and digest(export) != meta["weights"]:
                raise ValueError("changed export")
            contract = read(path / "contract.json")
            if a in ("A", "B"):
                fork = read(path / "fork.json")
                if (
                    fork["sha"] != parents[str(s)]["sha"]
                    or fork["adam"] != [contract["total"] // 2]
                    or read(path / "curve.json")[:11] != curve
                ):
                    raise ValueError("unpaired switch")
            state = torch.load(path / "last.pt", weights_only=False, map_location="cpu")
            exported = torch.load(export, weights_only=True, map_location="cpu")
            if set(state["model"]) != set(exported) or not all(
                torch.equal(t, exported[k]) for k, t in state["model"].items()
            ):
                raise ValueError("export does not match training")
            n = contract["total"]
            begin = n // 2 if a in ("A", "B") else 0
            end = n // 2 if a == "parent" else n
            logs = state["logs"]
            if (
                [entry["step"] for entry in logs] != list(range(begin + 1, end + 1))
                or state["curve"] != read(path / "curve.json")
                or state["step"] != end
            ):
                raise ValueError("step or validation logs")
            if (a in ("B", "C") and int(state["peira"]["step"]) != end - begin) or (
                a in ("A", "parent") and state["peira"] is not None
            ):
                raise ValueError("EMA state")
            records[key] = dict(
                **read(path / "complete.json"),
                order=contract["order"],
                mean_prediction=float(np.mean([entry["pred"] for entry in logs])),
                monitor=[entry for entry in logs if (entry["step"] - 1) % 50 == 0],
            )
        if len({records[f"{s}_{a}"]["order"] for a in ARMS}) != 1:
            raise ValueError("data order mismatch")
    return records


def report():
    receipt = verify_gpu1()
    records = audit()
    bank = Bank(final=True)
    scripted = routes()
    out = ROOT / "review"
    out.mkdir(exist_ok=True)
    atomic_json(out / "audit.json", dict(receipt=receipt, runs=records))
    atomic_json(
        out / "routes.json",
        {
            k: dict(
                states=s.tolist(), images_sha256=hashlib.sha256(x.tobytes()).hexdigest()
            )
            for k, (x, s) in scripted.items()
        },
    )
    near = []
    for e, t in bank.info["test"]:
        i = bank.offset[e] + t
        x, y = bank.file["state"][[i, i + 25]]
        near.append(
            bool(
                np.linalg.norm(x[:4] - y[:4]) < 20
                and abs(np.angle(np.exp(1j * (x[4] - y[4])))) < np.pi / 9
            )
        )
    rows, curves, cem, raw = {}, {}, {}, {}
    for s in SEEDS:
        for a in ARMS:
            key = f"{s}_{a}"
            path = ROOT / key
            ckpt = path / "exports/pusht"
            model = hydra.utils.instantiate(read(ckpt / "config.json"))
            model.load_state_dict(
                torch.load(
                    ckpt / "weights_epoch_1.pt", weights_only=True, map_location="cpu"
                )
            )
            model.cuda().eval()
            row, raw[key] = probe(model, bank, True)
            row.update(measure_routes(model, scripted))
            curves[key] = read(path / "curve.json")
            row.update(seed=s, arm=a, status=classify(curves[f"{s}_parent"]))
            if a in ("A", "B") and row["status"] == "selective_loss":
                row.update(
                    confirmation=recovery(curves[key]),
                    censored=recovery(curves[key]) is None,
                )
            rows[key] = row
            print(key, "probe", row["block"], row["agent"], flush=True)
            del model
    np.savez_compressed(
        out / "paired_probes.npz",
        **{k + "_" + col: v for k, item in raw.items() for col, v in item.items()},
    )
    atomic_json(out / "curves.json", curves)
    atomic_json(out / "readouts.json", rows)
    torch.cuda.empty_cache()
    for s in SEEDS:
        for a in "ABC":
            key = f"{s}_{a}"
            cem[key] = evaluate(ROOT / key)
            for col in ("success", "xy_error", "angle_error"):
                rows[key][col] = float(np.mean([r[col] for r in cem[key]["rows"]]))
            atomic_json(out / "planning.json", cem)
    comparisons = {a: compare(rows, cem, raw, a) for a in "BC"}
    criteria = screens(comparisons["B"])
    rescued = [
        s
        for s in SEEDS
        if rows[f"{s}_B"].get("confirmation") is not None
        and curves[f"{s}_A"][-1]["block"] < 0.7
        and min(curves[f"{s}_B"][-1][k] for k in ("block", "agent")) >= 0.7
    ]
    result = dict(
        comparisons=comparisons,
        screen=criteria,
        screen_pass=all(criteria.values()),
        eligible=[
            s for s in SEEDS if rows[f"{s}_parent"]["status"] == "selective_loss"
        ],
        rescue_examples=rescued,
        initially_in_goal=near,
        cube_authorized=False,
    )
    atomic_json(out / "results.json", result)
    atomic_json(out / "metrics.json", rows)
    fields = [
        "seed",
        "arm",
        "status",
        "block",
        "agent",
        "incremental",
        "rank",
        "block_rho",
        "agent_rho",
        "agent_jag",
        "block_jag",
        "confirmation",
        "success",
        "xy_error",
        "angle_error",
    ]
    with (out / "metrics.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows.values())
    print(json.dumps(result, indent=2), flush=True)
