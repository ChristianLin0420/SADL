"""Small numerical replay test independent of the full training schedule."""

from .aux import *
import io


def run():
    receive("replay")
    if "--deterministic" in sys.argv:
        torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.22)
    d = Data()
    aux = Auxiliary(d)
    tau = json.loads((T / "tau.json").read_text())
    ix = np.random.default_rng(918).choice(d.index, (2, 32), replace=False)
    m = model(9108)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0001, fused=True)
    reg = regularizer()

    def step(idx, i, arm):
        opt.zero_grad(set_to_none=True)
        x, a, index = get(batch(d, idx))
        h, z, values = task(m, reg, x, a, i, 9108)
        scores = aux(x, a, index, z)
        loss = h - tau[arm] * scores[arm]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        return torch.stack([*scores.values(), h, loss, norm]).detach()

    print(step(ix[0], 0, "S"))
    b = io.BytesIO()
    torch.save(
        [
            m.state_dict(),
            opt.state_dict(),
            reg.state_dict(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(),
        ],
        b,
    )
    for key in tau:

        def replay():
            b.seek(0)
            weights, states, r, cpu, gpu = torch.load(
                b, map_location="cpu", weights_only=False
            )
            m.load_state_dict(weights)
            opt.load_state_dict(states)
            reg.load_state_dict(r)
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu)
            return step(ix[1], 1, key), torch.cat(
                [p.detach().flatten().clone() for p in m.parameters()]
            )

        a, x = replay()
        v, y = replay()
        print(
            key,
            a.tolist(),
            "max abs loss/param diff",
            float((v - a).abs().max()),
            float((x - y).abs().max()),
        )
        torch.testing.assert_close(a, v, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    run()
