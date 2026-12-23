"""Compare encoder gradient scale and alignment at the same checkpoint."""

from .calibrate import *


def evaluate(name):
    receive("gradient_" + name)
    torch.cuda.set_per_process_memory_fraction(0.20)
    d = Data()
    aux = Auxiliary(d)
    m = model(9532)
    compact_encoder(m)
    tau = json.loads((T / "tau.json").read_text())
    params = [p for p in m.encoder.parameters() if p.requires_grad]
    arm = name.split("_")[1]
    if arm == "host":
        arm = "S"

    def grad(v):
        r = torch.autograd.grad(v, params, allow_unused=True, retain_graph=True)
        return torch.cat([a.flatten().float() for a in r if a is not None])

    results = []
    for percent in (0, 20, 60, 100):
        path = T / "models" / name / f"m{percent}.pt"
        if not path.exists():
            continue
        rng = np.random.default_rng(9532)
        for k in range(3):
            m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            torch.manual_seed(9532 + k)
            x, a, idx = get(batch(d, rng.choice(d.index, 256, replace=False)))
            h, z, _ = task(m, regularizer(), x, a, k, 9532)
            score = aux(x, a, idx, z, arm)
            g = grad(h)
            u = grad(-tau[arm] * score)
            row = dict(
                mark=percent,
                batch=k,
                method=arm,
                ratio=float(u.norm() / g.norm()),
                cosine=float(torch.nn.functional.cosine_similarity(g, u, dim=0)),
                norm=float(g.norm()),
                fit=name,
            )
            print(row)
            results.append(row)
            del h, z, x, score, g, u
    (T / f"pressure_{name}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    evaluate(sys.argv[1])
