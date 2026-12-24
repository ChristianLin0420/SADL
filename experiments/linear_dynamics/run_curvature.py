"""Exact-Hessian controls and stationarity-qualified contact diagnostics."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from mh_peira_svreg import SVRegLoss, direct_mh_peira_energy, energy_from_moments
from .runner import EnsembleWorldModel, write_json


def population_curvature(objective):
    """Unit-variance independent scalar competition, constructed positive control.

    One latent coordinate holds the arm. Actions explain variance .15 and
    innovation explains .0036; object persistence is .995. This analytically
    constructed control is distinct from the contact benchmark's variances.
    """
    if objective not in ("svreg", "peira_only", "joint"):
        raise ValueError(objective)
    phi = torch.tensor([.92, .995], dtype=torch.float64)
    kappa = torch.tensor([np.sqrt(.15), 0.], dtype=torch.float64)
    innovation = 1 - phi.square() - kappa.square()

    def loss(parameters):
        w, a, b = parameters[:2][None], parameters[2:3, None], parameters[3:4, None]
        n = 2 * w @ w.T
        energy = sum(energy_from_moments(2 * (w * phi.pow(h)) @ w.T, n, .1)["energy"].sum() for h in (1, 2, 4, 8)) / 4
        prediction = (a @ w - w * phi).square().sum() + (b[:, 0] - w @ kappa).square().sum() + (w.square() * innovation).sum()
        floor = (1 - (w.square().sum() + 1e-8).sqrt()).clamp_min(0).square()
        if objective == "peira_only":
            return energy
        return prediction + floor + (energy if objective == "joint" else 0)

    def at_scale(scale):
        return torch.tensor([scale, 0., .92, scale * np.sqrt(.15)], dtype=torch.float64)

    result = minimize_scalar(lambda w: float(loss(at_scale(w))), method="bounded", bounds=(.001, 3.), options={"xatol": 1e-14})
    p = at_scale(result.x).requires_grad_()
    gradient = torch.autograd.grad(loss(p), p)[0]
    hessian = torch.autograd.functional.hessian(loss, p)
    direction = torch.tensor([0., 1., 0., 0.], dtype=torch.float64)
    eps = 1e-3
    delta = float((loss(p + eps * direction) + loss(p - eps * direction)) * .5 - loss(p))
    norm, curvature = float(gradient.norm()), float(hessian[1, 1])
    return dict(setting="independent_population_one_coordinate", objective=objective, parameters=p.detach().tolist(),
                gradient_norm=norm, object_hessian_min=curvature, finite_even_difference=delta, perturbation=eps,
                strict_saddle_evidence=norm < 1e-6 and curvature < -1e-6 and delta < 0,
                caveat="constructed independent-mode control; not contact dynamics or nonlinear predictor")


def contact_curvature(dataset, seed, k, objective, config):
    # Predeclared random windows, shared by objectives and latent dimensions.
    rng = np.random.default_rng(seed + 82000)
    episodes = rng.integers(len(dataset["train"]["observations"]), size=64)
    times = rng.integers(dataset["train"]["observations"].shape[1] - 16, size=64)
    observations = torch.as_tensor(np.stack([dataset["train"]["observations"][e, t:t+17] for e, t in zip(episodes, times)]), dtype=torch.float64)
    actions = torch.as_tensor(np.stack([dataset["train"]["actions"][e, t:t+16] for e, t in zip(episodes, times)]), dtype=torch.float64)
    mixing = torch.as_tensor(dataset["train"]["mixing"], dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed + 80000)
    arm = torch.nn.Parameter(torch.randn(k, 2, generator=generator, dtype=torch.float64) * .3)
    model = EnsembleWorldModel([dataset], [seed], k, "biased").double()
    predictor_parameters = [p for name, p in model.named_parameters() if name != "encoder"]
    directions = torch.randn(k, 64, generator=generator, dtype=torch.float64)
    directions /= directions.norm(dim=0)
    svreg = SVRegLoss(eps=1e-8)

    def loss(w):
        z = observations @ w.T
        prediction = (model.predict(z[None], actions[None])[0] - z[:, 1:]).square().mean()
        energy = direct_mh_peira_energy(z)
        if objective == "peira_only":
            return energy
        floor = config["svreg_weight"] * svreg(z, directions=directions)
        return prediction + floor + (config["alpha"] * energy if objective == "joint" else 0)

    optimizer = torch.optim.LBFGS([arm, *predictor_parameters], max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        value = loss(arm @ mixing[:, :2].T)
        value.backward()
        return value

    optimizer.step(closure)
    w = (arm @ mixing[:, :2].T).detach().requires_grad_()
    gradients = torch.autograd.grad(loss(w), (w, *predictor_parameters), allow_unused=True)
    norm = float(sum(g.square().sum() for g in gradients if g is not None).sqrt())
    base = w.detach()

    def restricted(delta):
        return loss(base + delta.reshape(k, 2) @ mixing[:, 2:4].T)

    origin = torch.zeros(k * 2, dtype=torch.float64)
    hessian = torch.autograd.functional.hessian(restricted, origin)
    eigenvalues, eigenvectors = torch.linalg.eigh((hessian + hessian.T) * .5)
    eps, direction = 1e-3, eigenvectors[:, 0]
    delta = float((restricted(origin + eps * direction) + restricted(origin - eps * direction)) * .5 - restricted(origin))
    return dict(setting="finite_contact_tanh_mlp_predictor", seed=seed, latent_dim=k, objective=objective,
                gradient_norm=norm, stationary=norm < 1e-6, eigenvalues=eigenvalues.tolist(), object_hessian_min=float(eigenvalues[0]),
                finite_even_difference=delta, perturbation=eps,
                strict_saddle_evidence=norm < 1e-6 and float(eigenvalues[0]) < -1e-6 and delta < 0,
                projection_count=64, windows=64, window_sampling_seed=seed+82000,
                caveat="benchmark prediction architecture; arm-constrained candidate, exact current-moment loss; finite-sample stationarity is required")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/mh_peira"))
    args = parser.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(1)
    controls = [population_curvature(objective) for objective in ("svreg", "peira_only", "joint")]
    write_json(root / "population_curvature.json", controls)
    frozen = json.loads((root / "frozen_config.json").read_text())
    rows = []
    for seed in range(20):
        with (root / "data" / f"seed{seed}.pkl").open("rb") as file:
            dataset = pickle.load(file)
        for k in (4, 6):
            for objective in ("svreg", "peira_only", "joint"):
                config = frozen["configurations"]["svreg" if objective == "svreg" else "mh_peira_svreg"]
                rows.append(contact_curvature(dataset, seed, k, objective, config))
        write_json(root / "contact_curvature.json", rows)
        print(f"curvature seeds {seed+1}/20", flush=True)
    write_json(root / "CURVATURE_COMPLETE.json", dict(controls=len(controls), contact_candidates=len(rows)))


if __name__ == "__main__":
    main()
