"""Training-only visual action bank with explicit witness IDs at each replan."""

import torch
import time
import numpy as np
from experiments.cube.train import ROOT, Images, pixels, read, digest
from sic_solver import TimedCEMSolver


class VisualPrior(TimedCEMSolver):
    @torch.no_grad()
    def build(self, proc, tasks, kind):
        tick = time.monotonic()
        self.kind = kind
        split = read(ROOT / "split.json")
        ep = np.array(split["train"][:1024])
        forbidden = set(tasks)
        for k in ("val", "fit", "test", "plan"):
            forbidden.update(split[k])
        assert len(set(ep)) == 1024 and not forbidden.intersection(ep)
        im = Images()
        idx = ep[:, None] * 201 + np.arange(0, 201, 5)
        data = []
        for rows in np.array_split(idx.ravel(), 82):
            z = self.model.encode({"pixels": pixels(im(rows))[:, None]})["emb"][:, 0]
            data.append(z.float())
        bank = torch.cat(data).view(len(ep), 41, -1)
        var = bank.var((0, 1), correction=0)
        self.scale = (var + 0.1 * var.mean()).rsqrt()
        self.center = bank.mean((0, 1))
        bank = (bank - self.center) * self.scale
        self.keys = (
            torch.cat((bank[:, :36], bank[:, 5:]), -1).flatten(0, 1).contiguous()
        )
        actions = np.load(ROOT / "actions.npy", mmap_mode="r")
        raw = actions[idx[:, :36].reshape(-1, 1) + np.arange(25)]
        assert raw.shape == (36864, 25, 5) and np.isfinite(raw).all()
        self.commands = torch.as_tensor(
            proc.transform(raw), device="cuda", dtype=torch.float32
        ).view(-1, 5, 25)
        assert torch.isfinite(self.keys).all()
        self.witness = []
        return dict(
            seconds=time.monotonic() - tick,
            entries=len(self.keys),
            split=digest(ROOT / "split.json"),
            k=8,
        )

    @torch.no_grad()
    def solve(self, info_dict, init_action=None):
        tick = time.monotonic()
        views = []
        for name in ("pixels", "goal"):
            im = torch.as_tensor(info_dict[name], device="cuda", dtype=torch.float32)
            assert im.shape[-3:] == (3, 224, 224)
            views.append(im.reshape(len(im), -1, 3, 224, 224)[:, -1:])
        pair = self.model.encode({"pixels": torch.cat(views, 0)})["emb"][:, 0].float()
        x, y = ((pair - self.center) * self.scale).chunk(2, 0)
        query = torch.cat((x, y), 1)
        ix = torch.cdist(query, self.keys).topk(8, largest=False).indices
        mean = self.commands[ix].mean(1)
        assert mean.isfinite().all()
        self.witness.append(ix.cpu().tolist())
        duration = time.monotonic() - tick
        if self.kind == "guide":
            result = super().solve(info_dict, init_action=mean)
        else:
            assert self.kind == "retrieve"
            self.last_timing = dict(
                get_cost_calls=0,
                candidate_action_sequences=0,
                candidate_action_steps=0,
                actor_warmstart_enabled=0,
            )
            self.timing_history.append(self.last_timing)
            result = dict(actions=mean.cpu(), timing=self.last_timing)
        self.timing_history[-1].update(lookup_seconds=duration, queries=len(mean))
        return result
