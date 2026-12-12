"""Post-hoc robustness checks. No intervention or model selection."""

import numpy as np
import torch
import pandas as pd
from .train import OUT, ROOT, SEEDS, gpu, read, digest, cap
from .stimuli import scenes, starts
from experiments.pusht.data import Bank
from experiments.pusht.probe import features
from train_mixed import pilot_model
from protocol import pilot_cell
from .report import METHODS
from .measure import norm


@torch.no_grad()
def main():
    gpu()
    bank = Bank(final=True)
    _, train, y = bank.probes["train"]
    eps, test, v = bank.probes["test"]
    agent = scenes()["agent"][0].reshape(24, 41, 224, 224, 3)
    a = bank.actions[
        torch.as_tensor(starts(bank)[:, None] + np.arange(40), device="cuda")
    ].reshape(512, 8, 10)
    moves = np.diff(v.reshape(512, 8, 6)[:, 6:8, :2], axis=1)[:, 0]
    rows = []
    for method, mode in METHODS.items():
        path = ROOT if mode == "original" else OUT / mode
        if not (path / "finals.json").exists():
            continue
        for seed in SEEDS:
            key = f"{seed}_{'C' if method == 'E' else method[-1]}"
            model, _ = pilot_model(pilot_cell(seed, 256), 10)
            chk = path / key / "last.pt"
            assert digest(chk) == read(path / "finals.json")[key]["sha"]
            model.load_state_dict(
                torch.load(chk, map_location="cpu", weights_only=False)["model"]
            )
            if mode == "stress":
                model.projector.register_forward_hook(cap)
            model.cuda().eval()
            # Encode all 41 frames of each scene in its own forward pass.
            constant = np.array(
                [
                    np.all(f == f[:, 0:1], axis=(1, 2))
                    for f in (features(model, frames) for frames in agent)
                ]
            ).sum(0)
            fit = features(model, train)[0]
            x = features(model, test)[0]
            z = torch.as_tensor(
                x.reshape(512, 8, 192), device="cuda", dtype=torch.float32
            )
            pred = (
                model.predict(z[:, 4:7], model.action_encoder(a[:, 4:7]))[:, -1]
                .double()
                .cpu()
                .numpy()
            )
            scale = fit.std(0).clip(1e-8)
            t = (fit - fit.mean(0)) / scale
            target = y[:, :4]
            for reg in [0.001, 1.0, 100.0]:
                w = (
                    np.linalg.solve(
                        t.T @ t + reg * np.eye(192), t.T @ (target - target.mean(0))
                    )
                    / scale[:, None]
                )
                vhat = (x - fit.mean(0)) @ w + target.mean(0)
                score = 1 - ((vhat - v[:, :4]) ** 2).sum(0) / (
                    (v[:, :4] - v[:, :4].mean(0)) ** 2
                ).sum(0)
                err = norm((pred - x[6::8]) @ w[:, :2] - moves)
                residual = (vhat[:, 2:4] - v[:, 2:4]).reshape(-1, 8, 2) ** 2
                per_clip = residual.sum((1, 2))
                worst = per_clip.argmax()
                keep = np.arange(len(eps)) != worst
                yy = v[:, 2:4].reshape(-1, 8, 2)[keep].reshape(-1, 2)
                leave = 1 - residual[keep].sum((0, 1)) / ((yy - yy.mean(0)) ** 2).sum(0)
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        ridge=reg,
                        Z_flat=constant[0],
                        H_flat=constant[1],
                        agent=score[:2].mean(),
                        block=score[2:].mean(),
                        worst_episode=int(eps[worst]),
                        worst_share=per_clip.max() / per_clip.sum(),
                        block_leave_worst=leave.mean(),
                        hold=norm(moves).mean(),
                        mean_error=err.mean(),
                        median_error=np.median(err),
                        p90=np.quantile(err, 0.9),
                    )
                )
            print(method, seed, constant, flush=True)
            del model
    pd.DataFrame(rows).to_csv(OUT / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
