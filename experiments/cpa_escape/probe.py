"""Fixed-weight evidence on the 512 new paired test roots with feature substitutions."""

from .update import *


def run(seed, menu):
    mark(f"probe{seed}_{menu}")
    tag = f"{seed}_{menu}"
    cl = json.loads((T / "selection.json").read_text())[str(menu)]
    eta = cl["step"]["cpa"]
    m = load().requires_grad_(False)
    net = loadhead(tag, "base")
    b = {k: tt(v) for k, v in np.load(T / "scores" / f"{tag}.npz").items()}
    # evaluate the frozen nonlinear predictor from current history with identical menus
    # use the highest IDs first since these blocks arrive earlier
    for low, high in [(240, 288), (224, 240)]:
        d = data(1, low, high, menu)
        phi = earlier(d, b)
        lit = dict(d, im=0.88 * d["im"] + 18 / 255)
        common = (phi + swap(phi)) / 2
        rec = {}
        for k, x in [
            ("correct", phi),
            ("swap", swap(phi)),
            ("light", earlier(lit, b)),
            ("common", common),
            ("base", phi * 0),
        ]:
            dx = eta * x @ b["cpa"].T @ b["N"].T
            rec[k] = cpu(nonlinear(m, net, d, dx))
        # Each row scores both physical halves. Compare to own-menu success separately.
        files = [T / "blocks" / f"1_{i:03d}.npz" for i in range(low, high)]
        a = tt(np.concatenate([np.load(f)["a"] for f in files]))
        y = np.concatenate([np.load(f)["hit"] for f in files]).any(-1)
        ix = np.arange(8) if not menu else np.r_[0, 8:15]
        rec["y"] = y[:, np.r_[ix, ix + 15]]
        for k, x in [("joint", phi), ("jointbase", phi * 0)]:
            arr = []
            for off in [0, 15]:
                v = dict(d, a=a[:, ix + off])
                arr.append(cpu(nonlinear(m, net, v, eta * x @ b["cpa"].T @ b["N"].T)))
            rec[k] = np.concatenate(arr, axis=1)
        np.savez_compressed(T / "scores" / f"probe{tag}_{low}.npz", **rec)
        print(tag, low, flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
