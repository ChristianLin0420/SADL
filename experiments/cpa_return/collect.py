"""Measure all common prefixes under a fixed one-replan continuation."""

from experiments.cpa_feedback.common import *

T = R / "ret"


def device(tag):
    receipt("ret_" + tag)
    (D / ("ret_" + tag + ".json")).replace(T / (tag + ".json"))


@torch.no_grad()
def plan(model, z, g, u):
    h = z[:, None]
    history = torch.as_tensor((u - mean) / std, device="cuda", dtype=z.dtype).reshape(
        len(z), 1, 10
    )
    out = []
    for j in range(5):
        a = command(model, h[:, -1], g, history[:, -1])
        out.append(a)
        if j < 4:
            h, history = model.rollout_one_step(h, a, history, 3)
    return torch.stack(out, 1).reshape(-1, 25, 2).cpu().numpy() * std + mean


def alternatives(a):
    perp = a[..., ::-1] * np.array([1, -1], dtype="f")
    ramp = np.linspace(1, -1, 25, dtype="f")[:, None]
    out = np.stack(
        [
            a,
            a * 0.78,
            a * 1.22,
            a + 0.23 * perp,
            a - 0.23 * perp,
            a + 0.34 * ramp * perp,
            a - 0.34 * ramp * perp,
            a * 0.48,
        ],
        axis=-3,
    )
    out[..., 1:, :, :] = out[..., 1:, :, :].clip(-1, 1)
    return out


def context(e, i):
    x, g, rgb, *_ = scene(e, i)
    if i >= 99000:
        # Hold out simultaneous changes in angle and displacement.
        for sign in [1, -1]:
            y = x.copy()
            if i % 2:
                y[:, 4] = (y[:, 4] + np.array([-0.23, 0.23]) * sign) % (2 * np.pi)
            else:
                v = y[0, 2:4] - y[0, :2]
                y[:, 2:4] += (
                    sign
                    * np.array([[1], [-1]])
                    * np.array([-v[1], v[0]])
                    / np.linalg.norm(v)
                    * 13
                )
            try:
                for row in y:
                    reset(e, row)
                    assert not e.eval_state(g, row)[0]
            except AssertionError:
                continue
            return y, g, rgb
        return context(e, i + 100000)
    return x, g, rgb


@torch.no_grad()
def run(worker, count):
    device(f"collect{worker}")
    m = load()
    e = env()
    es = [env() for _ in range(32)]
    start = time.time()
    for i in range(97000 + worker, 97768, count):
        gather(i, m, e, es, start, i < 97000 + count)
    for i in range(99000 + worker, 99256, count):
        gather(i, m, e, es, start, False)


def gather(i, m, e, es, start, verify):
    dest = T / "roots" / f"{i}.npz"
    if dest.exists():
        return
    x, g, goal = context(e, i)
    for j, b in enumerate(es):
        reset(b, x[j // 16], g)
    rgb = np.stack([es[0].render(), es[16].render(), goal])
    z = code(m, rgb)
    prev = np.zeros((2, 5, 2), "f")
    init = plan(m, z[:2], z[2:].expand(2, -1), prev)
    if verify:
        info = dict(
            pixels=pixels(rgb[:2])[:, None],
            goal=pixels(rgb[[2, 2]])[:, None],
            action=torch.tensor((prev - mean) / std, device="cuda").reshape(2, 1, 10),
        )
        ref = m.get_action(info, horizon=5).reshape(2, 25, 2).cpu().numpy() * std + mean
        np.testing.assert_allclose(init, ref, atol=2e-5)
    a = alternatives(init).reshape(16, 25, 2)
    u = np.tile(a, (2, 1, 1))
    hit1, st = zip(*(play(b, v) for b, v in zip(es, u)))
    t = code(m, np.stack([b.render() for b in es]))
    a2 = plan(m, t, z[2:].expand(32, -1), u[:, -5:])
    hit2, end = zip(*(play(b, v) for b, v in zip(es, a2)))
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            rgb=rgb,
            x=x,
            g=g,
            z=z.cpu().numpy(),
            a=a,
            t=t.cpu().numpy().reshape(2, 16, -1),
            hit=np.stack([hit1, hit2], 1).reshape(2, 16, 2),
            st=st,
            end=end,
        )
    tmp.replace(dest)
    print(i, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
