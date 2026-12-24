"""Independent worker for prefix-only diagnostics. No feedback into fitting."""

import torch
from .pilot import setup, path, sys, np, atomic_json, T, R, time, choose
from .certificate import history


def main(s):
    r = setup(s, "trajectory")
    for i in [256, 768, 1024, 1280, 1536, 1792, 2048, 2304]:
        f = path(s, {256: "warm", 2304: "fork"}.get(i, "prefix"))
        while not f.exists():
            time.sleep(5)
        while True:
            r.restore(f)
            if r.i >= i:
                break
            time.sleep(8)
        if r.i != i:
            print("missing", i, "found", r.i)
            continue
        z, u = r.targets.moments(r)
        np.savez_compressed(R / f"{s}_traj{i}.npz", z=z, u=u)
        d, _ = choose(z, u)
        atomic_json(T / f"{s}_traj{i}.json", d)
        print(s, i, d.get("distance"), flush=True)
    # Actual minibatch whiteners for both future blocks, never used for selection.
    lows = []
    for i in range(2304, 2560):
        starts = r.batch(i)
        a = r.b.actions[torch.as_tensor(starts[:, None] + np.arange(35), device="cuda")]
        h = (
            history(a.reshape(256, 7, 5, 2).mean(2).cpu().numpy())
            .reshape(-1, 4)
            .astype(float)
        )
        lows.append(np.linalg.cholesky(h.T @ h / len(h)))
    np.save(T / f"{s}_whitening.npy", lows)


if __name__ == "__main__":
    main(int(sys.argv[1]))
