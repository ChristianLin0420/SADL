from .common import *


@torch.no_grad()
def run(worker, workers, start, total, tag):
    receipt(f"{tag}_{worker}")
    model = load()
    envs = [env() for _ in range(32)]
    e = env()
    t0 = time.time()
    for i in range(start + worker, start + total, workers):
        dest = D / f"{tag}_{i}.npz"
        if dest.exists():
            continue
        x, goal, aim, v, n, cmd = scene(e, i)
        for j, b in enumerate(envs):
            reset(b, x[j // 16], goal)
        init = np.stack([envs[j].render() for j in (0, 16)])
        images = np.concatenate([init, aim[None]])
        emb = code(model, images)
        ref = raw(model, emb[:2], emb[2:].expand(2, -1), np.zeros((2, 5, 2), "f"))
        if i < start + workers:
            info = {
                "pixels": pixels(init)[:, None],
                "goal": pixels(np.stack([aim, aim]))[:, None],
                "action": torch.tensor(np.tile(-mean / std, 5), device="cuda")[
                    None, None
                ].expand(2, 1, -1),
            }
            check = (
                model.get_action(info, horizon=5)[:, 0].reshape(2, 5, 2).cpu().numpy()
                * std
                + mean
            )
            np.testing.assert_allclose(ref, check, atol=2.0e-5)
        commands = bank(i, v, n, ref)
        a = np.tile(commands, (2, 1, 1))
        g = emb[2:].expand(32, -1)
        steps = []
        states = []
        plans = []
        for k in range(10):
            plans.append(a.copy())
            h, s = zip(*(play(b, u) for b, u in zip(envs, a)))
            steps.append(h)
            states.append(s)
            if k == 9:
                break
            rgb = np.stack([b.render() for b in envs])
            z = code(model, rgb)
            if k == 0:
                z1 = z.cpu().numpy()
                u = torch.tensor((a - mean) / std, device="cuda").reshape(32, 1, 10)
                pred = (
                    model.predict(
                        emb[:2].repeat_interleave(16, 0)[:, None],
                        model.action_encoder(u),
                    )[:, 0]
                    .cpu()
                    .numpy()
                )
            a = raw(model, z, g, a)
        outcome = np.array(steps).T.reshape(2, 16, 10)
        np.savez_compressed(
            dest.with_suffix(".tmp.npz"),
            id=i,
            x=x,
            goal=goal,
            goal_cmd=cmd,
            actions=commands,
            hit=outcome,
            states=np.array(states).transpose(1, 0, 2).reshape(2, 16, 10, 7),
            plan=np.array(plans).transpose(1, 0, 2, 3).reshape(2, 16, 10, 5, 2),
            embedding=emb.cpu().numpy(),
            first=z1,
            pred=pred,
        )
        dest.with_suffix(".tmp.npz").replace(dest)
        np.savez_compressed(R / f"frames_{tag}_{i}.npz", x=images)
        print(i, time.time() - t0, flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:5]), sys.argv[5])
