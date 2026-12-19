"""Run the archived trainer unchanged in a sandbox. Capture pre-commit tensors."""

import json, tempfile, shutil, argparse
from pathlib import Path
import numpy as np, torch, pandas as pd
from experiments.rank import train
from experiments.isolation.identify import OLD, ROOT, SEEDS

E = ROOT / "contact/evidence"
folder = OLD / "models/scarce_11200_dev"


class Capture(train.CheckedAdam):
    def __init__(self, m, opt, guard):
        super().__init__(m, opt, guard)
        self.model = m
        self.iteration = 0

    def step(self, *args, **kw):
        self.iteration += 1
        if self.iteration == 450:
            j = slice(16, 32)
            data = {}

            def add(k, x):
                data[k] = x[j].detach().cpu().numpy().copy()

            add("age", self.age)
            for (name, p), (m, v) in zip(self.model.named_parameters(), self.mom):
                b = m.lerp(p.grad, 0.1)
                c = v.mul(0.999).addcmul_(p.grad, p.grad, value=0.001)
                age = (self.age + 1).view(-1, *([1] * (p.ndim - 1)))
                h = (c / (1 - 0.999**age)).sqrt() + 1e-8
                d = -self.lr * b / (1 - 0.9**age) / h
                for k, x in [
                    ("w", p),
                    ("grad", p.grad),
                    ("move", d),
                    ("H", h),
                    ("m", m),
                    ("v", v),
                ]:
                    add(k + "_" + name, x)
                if name == "encoder":
                    add("project", self.project(d)[0])
            np.savez_compressed(E / "adam.npz", **data)
        return super().step(*args, **kw)


def run():
    args = json.loads((folder / "receipt.json").read_text())["args"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        # Historical launch checks were completed at archive creation. Use a
        # temporary copy of those metadata and redirect every trainer write.
        for key in ("scarce_11200.npz", "screen.json", "frozen.json"):
            shutil.copy(OLD / key, path / key)
        train.ROOT = path
        train.CheckedAdam = Capture
        groups = train.groups
        train.groups = lambda *a: groups(*a)[-1:]
        train.run(argparse.Namespace(**args))
        new = path / "models/scarce_11200_dev"
        (E / "device.json").write_text(
            json.dumps(
                json.loads((new / "receipt.json").read_text())["device"], indent=2
            )
            + "\n"
        )
        old, now = [np.load(p / "C10.npz") for p in (folder, new)]
        a, b = [
            json.loads((p / "C10.json").read_text())["metrics"] for p in (folder, new)
        ]
        rows = []
        for i, s in enumerate(SEEDS):
            row = dict(
                seed=s,
                weights=max(abs(old[k][i] - now[k][i]).max() for k in old),
                readout=max(abs(a[i][k] - b[i][k]) for k in ("arm", "obj")),
            )
            rows.append(row)
        df = pd.DataFrame(rows)
        print(df)
        df.to_csv(E / "replay.csv", index=False)


if __name__ == "__main__":
    run()
