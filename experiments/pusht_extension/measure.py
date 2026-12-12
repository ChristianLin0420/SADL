"""Matched endpoint measurements, including crossed candidate-action assignments."""

import argparse
import hashlib
import numpy as np
import torch

from .train import OUT, ROOT, SEEDS, read, freeze, digest, cap, gpu
from .stimuli import scenes, forks, starts
from experiments.pusht.data import Bank
from experiments.pusht.probe import (
    features,
    ridge,
    probe,
    effective_rank,
    jaggedness,
    direct_mh_peira_energy,
)
from experiments.pusht.report import audit
from collapse_study.regularizers import (
    _canonical_capacity_fraction,
    _relative_excitation_capacity_fraction,
)
from train_mixed import pilot_model
from protocol import pilot_cell


def norm(x):
    return np.linalg.norm(x, axis=-1)


def decoder(x, y):
    scale = np.maximum(x.std(0), 1e-8)
    centered = (x - x.mean(0)) / scale
    w = np.linalg.solve(
        centered.T @ centered + 0.001 * np.eye(x.shape[1]), centered.T @ (y - y.mean(0))
    )
    return w / scale[:, None]


def route(z, path, weight, scale, sl):
    delta = z - z[0]
    target = path[:, sl] - path[0, sl]
    error = delta @ weight[:, sl] - target
    n = len(np.unique(z, axis=0))
    j = jaggedness(z)
    return dict(
        distinct=n,
        constant=int(n == 1),
        spread=norm(z - z.mean(0)).dot(norm(z - z.mean(0))) ** 0.5
        / len(z) ** 0.5
        / scale,
        relative_error=float(norm(error.ravel()) / norm(target.ravel())),
        jag=float(j) if np.isfinite(j) and n > 1 else None,
    )


def ranking(good, bad):
    return (good < bad).astype(float) + 0.5 * (good == bad)


@torch.no_grad()
def actions(model, bank, test, weight, scale, fork):
    images, errors, actual = fork
    e, _, v = bank.probes["test"]
    seq = test.reshape(len(e), 8, -1)
    z = torch.as_tensor(seq, device="cuda", dtype=torch.float32)
    a = bank.actions[
        torch.as_tensor(starts(bank)[:, None] + np.arange(40), device="cuda")
    ].reshape(len(e), 8, 10)
    true = a[:, 4:7].clone()
    foil = true.clone()
    foil[:, -1] = torch.roll(true[:, -1], 1, 0)
    pred, other = [
        model.predict(z[:, 4:7], model.action_encoder(u))[:, -1].double().cpu().numpy()
        for u in (true, foil)
    ]
    dp = pred - other
    d1, d2 = [norm(p - seq[:, 7]) for p in (pred, other)]
    movement = np.diff(v.reshape(len(e), 8, 6)[:, 6:8, :2], axis=1)[:, 0]
    rows = dict(
        episode=e,
        foil_episode=np.roll(e, 1),
        preference=ranking(d1, d2),
        ties=(d1 == d2).astype(int),
        response=norm(dp) / scale,
        latent_error=d1 / scale,
        latent_hold=norm(seq[:, 7] - seq[:, 6]) / scale,
        displacement_error=norm((pred - seq[:, 6]) @ weight[:, :2] - movement),
        displacement_hold=norm(movement),
        foil_error=norm((other - seq[:, 6]) @ weight[:, :2] - movement),
    )
    a1, a2 = features(model, images)[0].reshape(128, 2, -1).transpose(1, 0, 2)
    dz = a1 - a2
    dp = dp[:128]
    dot = (dp * dz).sum(-1)
    denom = norm(dp) * norm(dz)
    # Assignment SSE difference is twice the dot product. Zero means a tie.
    counter = dict(
        episode=e[:128],
        assignment=ranking(-dot, dot),
        ties=(dot == 0).astype(int),
        cosine=np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0),
        zero=(denom == 0).astype(int),
        differential_sq=(norm(dp - dz) / scale) ** 2,
        null_sq=(norm(dz) / scale) ** 2,
        pusher_error=norm(dp @ weight[:, :2] - actual[:, :2]),
        pusher_null=norm(actual[:, :2]),
        replay_error=norm(errors),
        image_effect=norm(dz) / scale,
    )
    return {
        name: {k: arr.tolist() for k, arr in d.items()}
        for name, d in [("action", rows), ("fork", counter)]
    }


def measure(model, bank, script, fork):
    _, train, y = bank.probes["train"]
    _, test, v = bank.probes["test"]
    fit = features(model, train)
    sample = features(model, test)
    scripted = {
        k: features(model, images).reshape(2, 24, 41, -1)
        for k, (images, _) in script.items()
    }
    result = {}
    for i, site in enumerate(["Z", "H"]):
        x = sample[i]
        w = decoder(fit[i], y)
        score, pred = ridge(fit[i], y, x, v)
        np.testing.assert_allclose(
            (x - fit[i].mean(0)) @ w + y.mean(0), pred, atol=1e-6
        )
        scale = norm(x.std(0))
        assert scale > 0
        metrics = dict(
            agent=np.mean(score[:2]),
            block=np.mean(score[2:4]),
            orientation=np.mean(score[4:]),
            rank=effective_rank(x),
            scale=scale,
        )
        for factor, sl in [("agent", slice(0, 2)), ("block", slice(2, 4))]:
            metrics[factor + "_routes"] = [
                route(z, path, w, scale, sl)
                for z, path in zip(scripted[factor][i], script[factor][1])
            ]
        result[site] = metrics
        if site == "Z":
            result.update(actions(model, bank, x, w, scale, fork))
    z, h = [torch.from_numpy(t).reshape(-1, 8, 192) for t in sample]
    result["energy"] = float(direct_mh_peira_energy(z, horizons=(1,)))
    result["excitation"] = float(
        _relative_excitation_capacity_fraction(h, snr=9.0, eps=1e-8)[0]
    )
    result["transmission"] = float(
        _canonical_capacity_fraction(
            h, z.transpose(0, 1), ridge=0.001, snr=9.0, eps=1e-8
        )[0]
    )
    return result


def main(mode):
    gpu()
    if mode == "original":
        assert len(audit()) == 12
    base = ROOT if mode == "original" else OUT / mode
    finals = read(base / "finals.json")
    folder = OUT / "diagnostics" / mode
    folder.mkdir(parents=True, exist_ok=True)
    bank = Bank(final=True)
    script = scenes()
    fork = forks(bank)
    inputs = {
        k: hashlib.sha256(v[0].tobytes()).hexdigest()
        for k, v in dict(**script, fork=fork).items()
    }
    freeze(
        folder / "inputs.json",
        dict(
            inputs=inputs,
            code=digest(__file__),
            stimuli=digest("experiments/pusht_extension/stimuli.py"),
            episodes=bank.probes["test"][0].tolist(),
        ),
    )
    print("stimuli ready", np.median(norm(fork[1])), flush=True)
    for arm in ["C"] if mode == "early" else ["A", "B", "C"]:
        for seed in SEEDS:
            key = f"{seed}_{arm}"
            path = base / key
            out = folder / (key + ".json")
            if out.exists():
                continue
            assert digest(path / "last.pt") == finals[key]["sha"]
            model, _ = pilot_model(pilot_cell(seed, 256), 10)
            state = torch.load(path / "last.pt", map_location="cpu", weights_only=False)
            assert state["step"] == 5017
            model.load_state_dict(state["model"])
            del state
            if mode == "stress":
                model.projector.register_forward_hook(cap)
            model.cuda().eval()
            result = measure(model, bank, script, fork)
            if mode == "original":
                original = read(ROOT / "review/metrics.json")[key]
                for metric in ("agent", "block", "rank"):
                    np.testing.assert_allclose(
                        result["Z"][metric], original[metric], atol=1e-6
                    )
            else:
                result["probe"] = probe(model, bank, True)[0]
            if mode == "stress":
                assert result["Z"]["rank"] <= 4.00001
            freeze(out, result)
            print(
                key,
                result["Z"]["agent"],
                result["Z"]["block"],
                np.mean(result["action"]["preference"]),
                np.mean(result["fork"]["assignment"]),
                flush=True,
            )
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["original", "early", "stress"])
    main(parser.parse_args().mode)
