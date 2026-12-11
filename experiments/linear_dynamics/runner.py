"""Independent seed replicas, matched samples, resumable frozen contracts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from mh_peira_svreg import MHPEIRALoss, SVRegLoss, direct_mh_peira_energy
from mh_peira_svreg.spectral_probes import distance_correlation, effective_rank, heldout_r2, jaggedness, moment_diagnostics
from .env import initial_encoder

METHODS = ("sg", "svreg", "slow_svreg", "peira", "mh_peira_svreg")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_digest():
    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    files = sorted((root / "src/mh_peira_svreg").glob("*.py")) + sorted((root / "experiments/linear_dynamics").glob("*.py"))
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def track_recovery(state, score, step):
    """Readable at initialization is not recovery from a content collapse."""
    was_readable = state.get("ever_readable", False)
    if score < .7 and was_readable and state["first_loss_step"] is None:
        state["first_loss_step"] = step
    if score >= .7 and not was_readable:
        state["acquisition_step"] = step
        state["ever_readable"] = True
    if score >= .7 and was_readable and state["first_loss_step"] is not None and state["recovery_step"] is None:
        state["recovery_step"] = step


def dataset_digest(dataset):
    digest = hashlib.sha256()
    for split in ("train", "validation", "probe_fit", "test"):
        for key in ("observations", "actions", "states", "mixing", "contacts"):
            array = np.ascontiguousarray(dataset[split][key])
            digest.update(f"{split}/{key}/{array.dtype}/{array.shape}".encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


class EnsembleWorldModel(nn.Module):
    def __init__(self, datasets, seeds, latent_dim, initialization, gate=None):
        super().__init__()
        self.encoder = nn.Parameter(torch.stack([initial_encoder(s, latent_dim, d["train"]["mixing"], initialization) for s, d in zip(seeds, datasets)]))
        first, second = [], []
        for seed in seeds:
            g = torch.Generator().manual_seed(seed + 30000)
            first.append(torch.randn(32, latent_dim + 2, generator=g) / math.sqrt(latent_dim + 2))
            second.append(torch.randn(latent_dim, 32, generator=g) * .1 / math.sqrt(32))
        self.first = nn.Parameter(torch.stack(first))
        self.second = nn.Parameter(torch.stack(second))
        self.b1 = nn.Parameter(torch.zeros(len(seeds), 32))
        self.b2 = nn.Parameter(torch.zeros(len(seeds), latent_dim))
        self.gate = nn.Parameter(torch.full((len(seeds), latent_dim), float(gate))) if gate is not None else None

    def encode(self, observations):
        return torch.einsum("retd,rkd->retk", observations, self.encoder)

    def predict(self, z, actions):
        x = torch.cat([z[..., :-1, :], actions], dim=-1)
        hidden = torch.tanh(torch.einsum("rbti,rhi->rbth", x, self.first) + self.b1[:, None, None])
        prediction = torch.einsum("rbth,rkh->rbtk", hidden, self.second) + self.b2[:, None, None]
        return z[..., :-1, :] + self.gate[:, None, None] * prediction if self.gate is not None else prediction


def _clip_independently(model):
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    norm = sum(g.flatten(1).square().sum(1) for g in gradients).sqrt()
    factor = (1 / norm.clamp_min(1)).detach()
    for g in gradients:
        g.mul_(factor.reshape(len(g), *([1] * (g.ndim - 1))))


@torch.no_grad()
def evaluate(model, datasets, split="test"):
    device = model.encoder.device
    fit_obs = torch.as_tensor(np.stack([d["probe_fit"]["observations"] for d in datasets]), device=device)
    test_obs = torch.as_tensor(np.stack([d[split]["observations"] for d in datasets]), device=device)
    fit, z = model.encode(fit_obs).cpu().numpy(), model.encode(test_obs).cpu().numpy()
    projections = moment_diagnostics(torch.as_tensor(z, device=device))
    rows = []
    for i, dataset in enumerate(datasets):
        f, x = fit[i].reshape(-1, fit.shape[-1]), z[i].reshape(-1, z.shape[-1])
        y_fit = dataset["probe_fit"]["states"].reshape(-1, dataset["probe_fit"]["states"].shape[-1])
        y_test = dataset[split]["states"].reshape(-1, dataset[split]["states"].shape[-1])
        row = dict(arm_r2=heldout_r2(f, y_fit[:, :2], x, y_test[:, :2]), effective_rank=effective_rank(x),
                   jaggedness=float(np.nanmean([jaggedness(v) for v in z[i]])), arm_distance_rho=distance_correlation(x, y_test[:, :2]))
        if y_test.shape[-1] >= 4:
            row["object_r2"] = heldout_r2(f, y_fit[:, 2:4], x, y_test[:, 2:4])
            row["object_retained"] = row["object_r2"] >= .7
            row["noise_r2"] = heldout_r2(f, y_fit[:, 4:], x, y_test[:, 4:])
        else:
            row["object_r2"] = row["arm_r2"]  # shared selection score in the separate circle test
            row["signal_r2"] = row["arm_r2"]
        for key, value in projections.items():
            row[key] = value[i]
        rows.append(row)
    return rows


def train_group(datasets, seeds, method, latent_dim, initialization, config, output, *, device="cuda:0"):
    if method not in (*METHODS, "slow_svreg_gate1"):
        raise ValueError(f"unknown method {method}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    contract = clean(dict(method=method, seeds=seeds, latent_dim=latent_dim, initialization=initialization,
                          config=config, source_digest=source_digest(), data=[dict(source_seed=d["train"]["source_seed"], radius=d["train"].get("radius"), shape=d["train"]["observations"].shape,
                          all_consumed_arrays_sha256=dataset_digest(d)) for d in datasets]))
    contract_path = output / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError(f"existing run contract differs: {output}")
    write_json(contract_path, contract)
    if (output / "results.json").exists():
        return json.loads((output / "results.json").read_text())
    slow = method.startswith("slow_svreg")
    gate = (1. if method == "slow_svreg_gate1" else .1) if slow else None
    model = EnsembleWorldModel(datasets, seeds, latent_dim, initialization, gate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    peira = MHPEIRALoss(latent_dim, horizons=(1,) if method == "peira" else (1, 2, 4, 8),
                        total_steps=config["steps"], replicas=len(seeds)).to(device)
    svreg = SVRegLoss(num_projections=64)
    observations = torch.as_tensor(np.stack([d["train"]["observations"] for d in datasets]), device=device)
    actions = torch.as_tensor(np.stack([d["train"]["actions"] for d in datasets]), device=device)
    initial = []
    for w, d in zip(model.encoder.detach().cpu(), datasets):
        m = torch.as_tensor(d["train"]["mixing"])
        mapped = w @ m
        den = mapped.square().sum().item()
        initial.append(dict(initial_arm_share=mapped[:, :2].square().sum().item() / den,
                            initial_object_share=mapped[:, 2:4].square().sum().item() / den if m.shape[1] >= 4 else None,
                            initial_distractor_share=mapped[:, 4:].square().sum().item() / den if m.shape[1] >= 8 else 0.,
                            initial_signal_rank=int(torch.linalg.matrix_rank(mapped[:, :4])),
                            initial_encoder_sha256=hashlib.sha256(w.numpy().tobytes()).hexdigest()))
    sampling = torch.Generator(device=device).manual_seed(900000 + seeds[0])
    projection = torch.Generator(device=device).manual_seed(950000 + seeds[0])
    index = torch.arange(len(seeds), device=device)[:, None, None]
    offset = torch.arange(17, device=device)[None, None]
    best, start, elapsed_before, train_seconds = -float("inf"), 0, 0., 0.
    recovery = [{"first_loss_step": None, "recovery_step": None} for _ in seeds]
    recent = [[] for _ in seeds]
    checkpoint_path = output / "last.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("contract") != contract:
            raise ValueError("checkpoint contract differs from run contract")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        peira.load_state_dict(checkpoint["peira"])
        sampling.set_state(checkpoint["sampling"].cpu())
        projection.set_state(checkpoint["projection"].cpu())
        start, best, elapsed_before = checkpoint["step"], checkpoint["best"], checkpoint["elapsed"]
        recovery, train_seconds = checkpoint["recovery"], checkpoint["train_seconds"]
        recent, initial = checkpoint["recent"], checkpoint["initial"]
    started = time.perf_counter()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    def snapshot(step, losses=None):
        nonlocal best
        validation, testing = evaluate(model, datasets, "validation"), evaluate(model, datasets, "test")
        values = []
        for i, (seed, val, test) in enumerate(zip(seeds, validation, testing)):
            if step == 0:
                initial[i].update(initial_object_r2=test["object_r2"], initial_arm_r2=test["arm_r2"])
            track_recovery(recovery[i], test["object_r2"], step)
            recent[i] = (recent[i] + [test])[-2:]
            values.append(clean(dict(seed=seed, method=method, latent_dim=latent_dim, initialization=initialization, step=step,
                                    validation=val, **test, **initial[i], loss=float(losses[i]) if losses is not None else None)))
        with (output / "metrics.jsonl").open("a") as file:
            for row in values:
                file.write(json.dumps(row, allow_nan=False) + "\n")
        score = float(np.mean([min(x["arm_r2"], x["object_r2"]) for x in validation]))
        improved = score > best
        best = max(score, best)
        elapsed = elapsed_before + time.perf_counter() - started
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), peira=peira.state_dict(),
                     sampling=sampling.get_state(), projection=projection.get_state(), step=step, best=best,
                     elapsed=elapsed, train_seconds=train_seconds, recovery=recovery, contract=contract, recent=recent, initial=initial)
        temporary = output / "last.tmp"
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)
        if improved:
            torch.save(state, output / "best.pt")
        return values, state

    if start == 0:
        snapshot(0)
    losses = None
    for step in range(start, config["steps"]):
        before = time.perf_counter()
        episode = torch.randint(observations.shape[1], (len(seeds), config["batch_size"], 1), device=device, generator=sampling)
        times = torch.randint(observations.shape[2] - 16, (len(seeds), config["batch_size"], 1), device=device, generator=sampling) + offset
        batch = observations[index, episode, times]
        action = actions[index, episode, times[..., :-1]]
        z = model.encode(batch)
        target = z[..., 1:, :].detach() if method == "sg" else z[..., 1:, :]
        losses = (model.predict(z, action) - target).square().mean((-3, -2, -1))
        if method in ("peira", "mh_peira_svreg"):
            losses = losses + config["alpha"] * peira(z)["loss"]
        if method in ("svreg", "mh_peira_svreg") or slow:
            losses = losses + config["svreg_weight"] * svreg(z, generator=projection)
        if slow:
            channels = z[..., -max(1, latent_dim // 8):]
            numerator = (channels[..., 1:, :] - channels[..., :-1, :]).square().sum(-1).mean((-2, -1))
            denominator = 2 * channels.flatten(-3, -2).var(-2, correction=0).sum(-1) + 1e-8
            losses = losses + numerator / denominator / config["svreg_weight"]
        if not torch.isfinite(losses).all():
            raise FloatingPointError(f"nonfinite {method} loss at {step}")
        optimizer.zero_grad(set_to_none=True)
        losses.sum().backward()
        _clip_independently(model)
        optimizer.step()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - before
        if (step + 1) % config["log_every"] == 0 or step + 1 == config["steps"]:
            values, state = snapshot(step + 1, losses.detach().cpu())
    if config["steps"] == start:
        values, state = snapshot(start, losses)
    torch.save(state, output / "epoch1.pt")
    elapsed = elapsed_before + time.perf_counter() - started
    results = [clean(dict(row, status="complete", **recovery[i],
                          arm_selective_persistent_loss=len(recent[i]) == 2 and all(r["object_r2"] < .7 and r["arm_r2"] >= .7 for r in recent[i]), elapsed_seconds=elapsed,
                          training_step_ms=train_seconds * 1000 / max(config["steps"], 1),
                          peak_memory_mib=torch.cuda.max_memory_allocated() / 2**20 if str(device).startswith("cuda") else 0.,
                          final_encoder_sha256=hashlib.sha256(model.encoder[i].detach().cpu().numpy().tobytes()).hexdigest())) for i, row in enumerate(values)]
    write_json(output / "results.json", results)
    return results


def summarize(rows):
    groups, pairs, failures = [], [], [r for r in rows if r.get("status") != "complete"]
    complete = [r for r in rows if r.get("status") == "complete"]
    dimensions = sorted({r["latent_dim"] for r in complete})
    initializations = sorted({r["initialization"] for r in complete})
    for k in dimensions:
        for init in initializations:
            for method in sorted({r["method"] for r in complete}):
                selected = [r for r in complete if (r["latent_dim"], r["initialization"], r["method"]) == (k, init, method)]
                if not selected:
                    continue
                score = np.array([r["object_r2"] for r in selected])
                groups.append(dict(latent_dim=k, initialization=init, method=method, n=len(score), object_r2_mean=float(score.mean()),
                                   object_r2_sd=float(score.std(ddof=1)) if len(score) > 1 else 0., retention_rate=float((score >= .7).mean()),
                                   arm_r2_mean=float(np.mean([r["arm_r2"] for r in selected]))))
            baseline = {r["seed"]: r for r in complete if (r["latent_dim"], r["initialization"], r["method"]) == (k, init, "svreg")}
            treatment = {r["seed"]: r for r in complete if (r["latent_dim"], r["initialization"], r["method"]) == (k, init, "mh_peira_svreg")}
            common = sorted(baseline.keys() & treatment.keys())
            if common:
                delta = np.array([treatment[s]["object_r2"] - baseline[s]["object_r2"] for s in common])
                rng = np.random.default_rng(24680)
                boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
                pairs.append(dict(latent_dim=k, initialization=init, seeds=common, n=len(common), mean=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist()))
    return clean(dict(groups=groups, paired_object_improvement=pairs, failures=failures))


def bootstrap_interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(24680)
    boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    return dict(n=len(values), mean=float(values.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())
