"""Post-lock teacher, mixed-menu and fixed-support evaluations."""

from .students import *


def run(j, n):
    mark(f"assess{j}")
    d = blockdata()
    cr = crossdata(d)
    for seed in range(j, 3, n):
        v, c, net = prepare(seed, d, cr)[5]
        p = v["pred"]
        results = expand(net, v, p)
        results.pop("u")
        y = v["y"]
        base = score(net, v, p)
        out = {**results, "base": base, "y": y}
        out["easy"] = (v["z"][:, 0] - v["z"][:, 1]).square().mean(1) <= (
            (d["z"][:1024, 0] - d["z"][:1024, 1]).square().mean(1).quantile(0.25)
        )
        out["before"] = (p - v["t"]).square().mean((1, 2))
        out["var"] = contrast(p).square().mean((1, 2))
        out["crossbase"] = score(net, c, c["pred"])
        out["crosslabels"] = c["y"]
        for key in methods:
            m = Student().cuda()
            m.load_state_dict(
                torch.load(T / f"out/student{seed}_{key}.pt", weights_only=True)
            )
            m.eval()
            with torch.no_grad():
                s, u = apply(m, key, v, net)
                raw = m(v, p)[:, :, :192]
                if key in ["ordinary", "score"]:
                    out[key + "_duplicate"] = s
                else:
                    bias = avg(torch.cat([raw, raw[:, 1:3]], 1))
                    out[key + "_duplicate"] = score(net, v, p + raw - bias)
                # Evaluate the same 16 physical plans with one reference distribution per pose.
                # The partner's commands cannot enter own-plan scoring.
                cp = c["pred"]
                w = m(c, cp)
                if key == "score":
                    other = (
                        score(net, c, cp) + w[:, :, -1] - avg(m(v, p)[:, :, -1])[256:]
                    )
                else:
                    other = score(
                        net,
                        c,
                        cp
                        + w[:, :, :192]
                        - (0 if key == "ordinary" else avg(raw)[256:]),
                    )
                out[key + "_fixed"] = other
                earlier = np.load(T / f"out/result{seed}_{key}.npz")
                assert np.array_equal(earlier["s"].argmax(1), s.cpu().numpy().argmax(1))
                err = (s - results["s"]).abs().amax(1)
                certified = results["valid"] & (err < results["m"] / 2)
                assert (win(s, y)[certified] == 1).all()
                out[key + "_sup"] = err
        save(T / f"out/assessment{seed}.npz", **out)
        print(seed, "verified")


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
