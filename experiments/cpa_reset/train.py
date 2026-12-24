from .host import *
from concurrent.futures import ThreadPoolExecutor
from protocol import learning_rate
import hashlib

cfg = dict(scheduler="cosine", warmup_fraction=0.01, lr=0.0005)


def save(obj, p):
    tmp = p.with_suffix(".temp")
    torch.save(obj, tmp)
    tmp.replace(p)


def run(seed, arm, path="normal"):
    name = f"{seed}_{arm}_{path}"
    receive(name)
    d = Data()
    m = model(seed)
    reg = regularizer()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0005, weight_decay=0.001, fused=True)
    folder = T / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    steps = len(d.index) // 256
    ix = (
        np.random.default_rng(seed)
        .permutation(d.index)[: steps * 256]
        .reshape(steps, 256)
    )
    markers = {round(steps * p / 100): p for p in [0, 2, 5, 10, 20, 40, 60, 80, 100]}
    end = steps
    if path != "normal":
        from .order import order

        ix = order(d, ix, seed, path)
        if arm == "prefix":
            end = round(0.2 * steps)
    print(name, steps, hashlib.sha256(ix.tobytes()).hexdigest())
    progress = folder / "resume.pt"
    i0 = 0
    if progress.exists() or (path != "normal" and arm != "prefix"):
        src = (
            progress
            if progress.exists()
            else folder.parent / f"{seed}_prefix_{path}" / "resume.pt"
        )
        c = torch.load(src, map_location="cpu", weights_only=False)
        m.load_state_dict(c["m"])
        opt.load_state_dict(c["opt"])
        reg.load_state_dict(c["reg"])
        i0 = c["step"]
        if src != progress:
            assert i0 == round(0.2 * steps)
        torch.set_rng_state(c["cpu"])
        torch.cuda.set_rng_state(c["cuda"])
        del c
    if arm not in ("host", "prefix"):
        from .aux import Auxiliary

        aux = Auxiliary(d)
        tau = json.loads((T / "tau.json").read_text())[arm]
    if not i0:
        save(m.state_dict(), folder / "m0.pt")
    start = time.time()
    with ThreadPoolExecutor(1) as pool:
        if i0 < end:
            f = pool.submit(batch, d, ix[i0])
        for i in range(i0, end):
            x, a, idx = get(f.result())
            if i + 1 < end:
                f = pool.submit(batch, d, ix[i + 1])
            opt.param_groups[0]["lr"] = learning_rate(cfg, i, steps)
            opt.zero_grad(set_to_none=True)
            loss, z, vals = task(m, reg, x, a, i, seed)
            if arm not in ("host", "prefix"):
                score = aux(x, a, idx, z, arm)
                loss = loss - tau * score
                vals = torch.cat([vals, score.detach().reshape(1)])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            del x, z, loss
            k = i + 1
            if k % 50 == 0 or k == end or k <= 3:
                print(
                    k,
                    vals.tolist(),
                    float(norm),
                    time.time() - start,
                    torch.cuda.max_memory_allocated() / 1e9,
                )
            if k in markers:
                save(m.state_dict(), folder / f"m{markers[k]}.pt")
            if k % 500 == 0 or k in markers or k == end:
                save(
                    dict(
                        step=k,
                        m=m.state_dict(),
                        opt=opt.state_dict(),
                        reg=reg.state_dict(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                    progress,
                )
    for key in ["config.json", "config.yaml", "action_stats.json"]:
        shutil.copy(A / key, folder / key)
    conf = json.loads((A / "training_config.json").read_text())
    conf.update(
        seed=seed,
        world_size=1,
        micro_batch=256,
        id=name,
        split="episode93051",
        steps=end,
        execution="reset",
        workers=1,
    )
    (folder / "training_config.json").write_text(json.dumps(conf))
    if end == steps:
        save(m.state_dict(), folder / "weights_epoch_1.pt")
    (folder / "done").write_text(str(end))


if __name__ == "__main__":
    run(int(sys.argv[1]), *sys.argv[2:])
