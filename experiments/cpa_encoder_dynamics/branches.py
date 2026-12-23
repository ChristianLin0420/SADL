"""Factorial version of cpa_interaction.base.Learner with independent cues and sampling."""

from .common import *
from experiments.cpa_interaction.base import (
    pixels,
    pilot_predict,
    pilot_terms,
    slowness,
)
from experiments.cpa_timing import probes


class Branch(Learner):
    def step(self, phase):
        i = self.i
        self.model.train()
        for group in self.opt.param_groups:
            group["lr"] = core.lr(i)
        self.opt.zero_grad(set_to_none=True)
        ids = np.random.default_rng(self.seed * 100000 + i).choice(
            self.data["comp" if phase[0] == "1" else "normal"], 64, replace=False
        )
        img = pixels(self.clips[ids].reshape(-1, 224, 224, 3)).reshape(
            64, 8, 3, 224, 224
        )
        a = self.b.actions[self.starts[ids, None] + self.rates].reshape(64, 8, 10)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model.encode({"pixels": img})["emb"]
            if self.adapter is not None:
                z = self.adapter(img, z)
            pred = pilot_predict(self.model, z, a)
            if self.slow:
                pred = z[:, :-1] + self.model.gate * pred
        z = z.float()
        loss, _, stats = pilot_terms(z, pred, self.floor, None, self.seed * 1000000 + i)
        if self.slow:
            v = slowness(z)
            loss = loss + v
            stats["slow"] = v
        elif self.aux is not None:
            u = a[:, :7].reshape(len(a), 7, 5, 2).mean(2)
            h = torch.cat([u[:, :-2], u[:, 1:-1]], -1)[None]
            aux = self.aux(z[None, :, 2:], h).sum()
            loss = loss + 0.003 * aux
            stats["h1"] = aux
        if phase != "H":
            v = self.cues[ids]
            p = (v[:, :, :2] - 256) / 100
            q = (v[:, :, 2:4] - 256) / 70
            angle = torch.stack([v[:, :, 4].sin(), v[:, :, 4].cos()], -1) * 1.414

            def cue(x, y):
                return (x - y.repeat(1, 1, x.size(2) // 2)).square().mean()

            reg = cue(z[:, :, :16], p)
            reg = reg * (1.0 if phase[2] == "1" else 0.25)
            if phase[1] == "1":
                reg = reg + 0.25 * cue(z[:, :, 16:32], q) + cue(z[:, :, 32:64], angle)
            stats["cue"] = reg
            loss = loss + reg
        if self.extra is not None:
            term, m = self.extra(self)
            stats.update(m)
            loss = loss + term
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        self.opt.step()
        self.i += 1
        row = {
            k: float(x.detach()) for k, x in dict(loss=loss, norm=norm, **stats).items()
        }
        assert np.isfinite(list(row.values())).all()
        self.logs.append(row)


def inputs():
    train = np.load("runs/visual/frames.npy", mmap_mode="r")[512:768].reshape(
        -1, 224, 224, 3
    )
    y = probes.label(np.load("runs/visual/data.npz")["state"][512:768])
    return train, y, dict(np.load("runs/cross/sweeps.npz"))


tags = ["agent", "block", "rotation"]


@torch.no_grad()
def measure(r, bank, full=True, prior=None):
    rng = core.rng_state()
    x, y, d = bank
    n = 24 if full else 4
    if not full:
        x, y = x[::4], y[::4]
    u = probes.features(r.model, x)
    v = [probes.features(r.model, d[k][: 41 * n]) for k in tags]
    out = {}
    for j, t in enumerate(["Z", "H"]):
        tr = u[j]
        scale = tr.std(0).clip(1.0e-8)
        a = (tr - tr.mean(0)) / scale
        w = (
            np.linalg.solve(a.T @ a + np.eye(192), a.T @ (y - y.mean(0)))
            / scale[:, None]
        )
        out[t] = {}
        for i, tag in enumerate(tags):

            def diff(x):
                x = x[:, 2 * i : 2 * i + 2].reshape(n, 41, 2)
                return x - x[:, :1]

            truth = diff(d[tag + "y"][: 41 * n])

            def error(weight):
                return (
                    np.linalg.norm(diff(v[i][j] @ weight) - truth, axis=(1, 2))
                    / np.linalg.norm(truth, axis=(1, 2))
                ).tolist()

            out[t][tag] = error(w)
            if prior is not None:
                out[t]["fixed_" + tag] = error(prior[t])
        out[t]["w"] = w
    coef = {t: out[t].pop("w") for t in ["Z", "H"]}
    core.restore_rng(rng)
    return out, coef


def wait(s):
    for _ in range(1800):
        f = O / f"{s}_A.json"
        if f.exists() and json.loads(f.read_text())["steps"] == 768:
            return
        time.sleep(2)
    raise TimeoutError(s)


def run(s, lane):
    setup(f"{s}_branches{lane}")
    wait(s)
    r = Branch(s)
    r.restore(D / f"{s}_A.pt")
    assert r.i == 768
    bank = inputs()
    act, coef = measure(r, bank)
    write(O / f"{s}_acq{lane}.json", act)
    for key in (
        ["101", "001", "111", "011", "H"] if lane == 0 else ["100", "000", "110", "010"]
    ):
        dest = O / f"{s}_{key}.json"
        if dest.exists():
            continue
        r.restore(D / f"{s}_A.pt")
        pulse = []
        t = time.time()
        for j in range(8):
            r.train_to(800 + j * 32, key, key)
            data, _ = measure(r, bank, False)
            pulse.append(data)
            write(O / f"{s}_{key}_pulse.json", pulse)
        r.save(D / f"cache/{s}_{key}.pt")
        final, _ = measure(r, bank, True, coef)
        write(
            dest,
            dict(
                seed=s,
                key=key,
                elapsed=time.time() - t,
                peak=torch.cuda.max_memory_allocated(),
                metrics=final,
                logs=r.logs[-256:],
                sha=digest(D / f"cache/{s}_{key}.pt"),
            ),
        )
        print(
            "complete",
            s,
            key,
            np.mean(final["Z"]["rotation"]),
            np.mean(final["Z"]["agent"]),
            flush=True,
        )


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
