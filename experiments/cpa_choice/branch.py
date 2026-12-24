"""Frozen-host prefix interventions. No learned weights or test-dependent menu."""

from .layers import B, forecast
from experiments.cpa_reset.host import Data, T, model, receive, pix
from experiments.cpa_feedback.common import env, scene, reset
import torch, numpy as np, sys, json, time, os
from sklearn.preprocessing import StandardScaler


def encode(m, images):
    return m.encode(dict(pixels=pix(torch.as_tensor(images, device="cuda"))[:, None]))[
        "emb"
    ][:, 0]


def rollout(m, z, u):
    return forecast(
        m, z[:, None].expand(-1, u.size(1), -1).reshape(-1, 1, 192), u.flatten(0, 1)
    ).reshape(len(z), u.size(1), 6, 192)


class Solver:
    def __init__(self, m, n):
        self.m = m
        self.z = torch.zeros(n, 192, device="cuda")
        self.g = torch.zeros_like(self.z)
        self.u = torch.zeros(n, 5, 10, device="cuda")
        self.s = torch.ones_like(self.u)
        self.e = torch.zeros(1, 300, 5, 10, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.pool, self.cost, self.elite = self.step()

    def step(self):
        a = self.u[:, None] + self.s[:, None] * self.e
        a[:, 0] = self.u
        cost = (rollout(self.m, self.z, a)[:, :, -1] - self.g[:, None]).square().sum(-1)
        ix = cost.topk(30, dim=1, largest=False).indices
        top = a[torch.arange(len(a), device="cuda")[:, None], ix]
        self.u.copy_(top.mean(1))
        self.s.copy_(top.std(1))
        return a, cost, ix

    def solve(self, z, g, noise, trace=False):
        self.z.copy_(z)
        self.g.copy_(g)
        self.u.zero_()
        self.s.fill_(1)
        logs = []
        for j in range(30):
            self.e.copy_(noise[j])
            self.graph.replay()
            if trace and j in (0, 14, 29):
                logs.append(
                    [a.clone() for a in (self.pool, self.cost, self.elite, self.u)]
                )
        return self.u.clone(), [torch.stack(v, 1).cpu().numpy() for v in zip(*logs)]


def natural(d):
    excluded = set()
    for path in (T / "out").glob("*_seed*/evaluation.txt.json"):
        excluded.update(json.loads(path.read_text())["eval_episodes"])
    ids = np.setdiff1d(d.val, list(excluded))
    rng = np.random.default_rng(986013)
    ids = rng.choice(ids, 256, replace=False)
    return ids, d.offset[ids] + rng.integers(d.l[ids] - 25)


def begin(e, x, g, paired):
    if paired:
        reset(e, x, g)
    else:
        e.reset(seed=901)
        e.block.velocity = (0.0, 0.0)
        e.block.angular_velocity = 0.0
        e._set_state(x.copy())
        e._set_goal_state(g.copy())


def execute(e, a):
    hit = 0
    states = []
    contact = []
    for k, u in enumerate(a):
        obs, _, done, _, _ = e.step(u.copy())
        if done and not hit:
            hit = k + 1
        contact.append(e.n_contact_points)
        if (k + 1) % 5 == 0:
            states.append(obs["state"].copy())
    return hit, states, contact


def make_menu(host, elite, rng):
    candidates = [v.copy() for v in host]
    for i in range(1024):
        j = i % len(host)
        if i < 8:
            a = elite[j, i % 3, rng.integers(30)]
        else:
            a = host[j] + rng.normal(0, [0.04, 0.12, 0.21][i % 3], (1, 2))
        if (
            np.abs(a).max() <= 1
            and min(np.linalg.norm(a - b) for b in candidates) > 1e-4
        ):
            candidates.append(a)
        if len(candidates) == 16:
            break
    assert len(candidates) == 16
    menu = np.array(candidates, dtype="f")[rng.permutation(16)]
    assert len(np.unique(menu.reshape(16, -1), axis=0)) == 16
    idx = np.array([np.flatnonzero((menu == a).all((1, 2))).item() for a in host])
    return menu, idx


def noise(seed):
    return torch.randn(
        30,
        1,
        300,
        5,
        10,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )


def setup(m, s):
    m.load_state_dict(
        torch.load(
            T / f"models/{s}_host_normal/m100.pt", map_location="cpu", weights_only=True
        )
    )
    m.set_actor_warmstart(False)


def inputs(d, e, i, ids, ix):
    if i < 256:
        k = ix[i]
        x = d.x[k : k + 1]
        goal = d.x[k + 25]
        init, aim = d.read(np.array([k, k + 25]))
        return x, goal, init[None], aim, int(ids[i]), int(k), 0
    for retry in range(100):
        key = 163000 + i - 256 + retry * 1000
        try:
            x, goal, aim, *_ = scene(e, key)
        except (AssertionError, RuntimeError):
            continue
        init = []
        for row in x:
            reset(e, row, goal)
            init.append(e.render().copy())
        return x, goal, np.stack(init), aim, -1, key, retry
    raise ValueError(i)


def physical(a, sc):
    return sc.inverse_transform(a.reshape(-1, 2)).reshape(*a.shape[:-2], 25, 2)


def scale(a, sc):
    return sc.transform(a.reshape(-1, 2)).reshape(*a.shape[:-2], 5, 10)


@torch.no_grad()
def run(j, n, batchsize):
    receive(f"choice_branch{j}")
    d = Data()
    ids, ix = natural(d)
    e = env()
    a = d.a[np.isin(d.ep, d.train)]
    sc = StandardScaler().fit(a[np.isfinite(a).all(1)])
    print(sc.mean_, sc.scale_, os.getpid())
    m = model(9860).eval()
    solver = Solver(m, 1)
    second = Solver(m, batchsize) if batchsize > 1 else solver
    t = time.time()
    count = 0
    for s in (9501, 9502, 9503):
        setup(m, s)
        for i in [
            k
            for l in range(256)
            for k in (l, 256 + l)
            if k % n == j and k % 3 == s - 9501
        ]:
            dest = B / f"root{i}.npz"
            if dest.exists():
                continue
            x, g, init, aim, ep, key, retry = inputs(d, e, i, ids, ix)
            paired = i >= 256
            z = encode(m, init)
            goal = encode(m, aim[None])
            ns = noise(981000 + i)
            root = [solver.solve(q, goal, ns, True) for q in z]
            u = torch.cat([r[0] for r in root]).cpu().numpy()
            pool, cost, elite, mu = [
                np.concatenate(v) for v in zip(*[r[1] for r in root])
            ]
            if count == 0:
                info = dict(
                    pixels=pix(torch.tensor(init[:1], device="cuda"))[:, None, None],
                    goal=pix(torch.tensor(aim[None], device="cuda"))[:, None, None],
                )
                ref = m.get_cost(info, torch.tensor(pool[:1, 0], device="cuda"))
                err = (
                    (ref - torch.tensor(cost[:1, 0], device="cuda")).abs().max().item()
                )
                print("native cost error", err)
                np.testing.assert_allclose(
                    ref.cpu().numpy(), cost[:1, 0], atol=0.001, rtol=0.0001
                )
            plan = physical(u, sc)
            selected = np.take_along_axis(pool, elite[..., None, None], 2)
            menu, idx = make_menu(
                plan[:, :5],
                physical(selected, sc)[..., :5, :],
                np.random.default_rng(985000 + i),
            )
            commands = np.repeat(plan[:, None], 16, 1)
            commands[:, :, :5] = menu
            assert np.array_equal(commands[np.arange(len(x)), idx], plan)
            first = []
            images = []
            worlds = []
            for row, cmds in zip(x, commands):
                for act in cmds:
                    w = env()
                    begin(w, row, g, paired)
                    first.append(execute(w, act))
                    images.append(w.render().copy())
                    worlds.append(w)
            h, states, contacts = map(np.array, zip(*first))
            zz = encode(m, np.stack(images))
            draw = noise(982000 + i)
            sec = torch.cat(
                [second.solve(sub, goal, draw)[0] for sub in zz.split(batchsize)]
            )
            repl = physical(sec.cpu().numpy(), sc)
            last = [execute(w, act) for w, act in zip(worlds, repl)]
            for w in worlds:
                w.close()
            h2, st2, c2 = map(np.array, zip(*last))
            hits = np.where(h, h, np.where(h2, h2 + 25, 0)).reshape(-1, 16)
            cmd = scale(commands, sc)
            pred = rollout(m, z, torch.tensor(cmd, device="cuda"))
            actual = zz.reshape(len(x), 16, -1)
            data = dict(
                i=i,
                s=s,
                key=key,
                ep=ep,
                retry=retry,
                x=x,
                g=g,
                init=init,
                aim=aim,
                plan=plan,
                idx=idx,
                commands=commands,
                repl=repl,
                states=states,
                contacts=contacts,
                hits=hits,
                end=st2,
                last_contacts=c2,
                pred=pred.cpu().numpy(),
                actual=actual.cpu().numpy(),
                goal=goal.cpu().numpy(),
                pool=pool,
                cost=cost,
                elite=elite,
                mu=mu,
                mean=sc.mean_,
                std=sc.scale_,
                images=images,
            )
            tmp = B / f"work{j}.npz"
            np.savez_compressed(tmp, **data)
            tmp.replace(dest)
            count += 1
            print(
                i,
                s,
                hits[np.arange(len(x)), idx],
                (hits > 0).sum(1),
                count,
                round(time.time() - t, 2),
            )


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
