"""Reproduce the primary trajectories and record functional changes on independent pairs."""

from .score import *


def run(s):
    setup(f"trajectory{s}")
    r = Branch(s)
    design = images("design")
    x = images("dev")[:64]
    X = images("fit")[:256]
    r.restore(checkpoint(s, "A"))
    v = small(r.model, design)[0].reshape(-1, 2, 192)
    targets = {}
    for kind in ("cue", "grid"):
        B, Q, _ = transform(kind, design, v)
        targets[kind] = (raw("fit", kind, X)[:256] @ B, raw("dev", kind, x)[:64] @ B, Q)

    def check():
        rng = core.rng_state()

        def paired(a):
            b = small(r.model, a)[0].reshape(-1, 2, 192)
            return b[:, 1] - b[:, 0]

        a, b = paired(X), paired(x)
        core.restore_rng(rng)
        row = {"step": r.i}
        for kind, (u, t, Q) in targets.items():
            for head, p in [("frozen", b @ Q.T), ("refit", ridge(a, u.mean(1), b))]:
                e = t - p[:, None]
                row[kind + "_" + head] = float((e[:, 0] * e[:, 1]).mean())
        return row

    for k in ["101", "100"]:
        r.restore(checkpoint(s, "A"))
        rows = [check()]
        for j in range(8):
            r.train_to(800 + j * 32, k, k)
            rows.append(check())
        m = torch.load(checkpoint(s, k), map_location="cpu", weights_only=False)[
            "model"
        ]
        drift = max(
            (w.cpu().double() - m[q].double()).abs().max().item()
            for q, w in r.model.state_dict().items()
        )
        write(O / f"trajectory_{s}_{k}.json", dict(rows=rows, drift=drift))
        print("matched", s, k, drift, flush=True)
        assert drift == 0


if __name__ == "__main__":
    run(int(sys.argv[1]))
