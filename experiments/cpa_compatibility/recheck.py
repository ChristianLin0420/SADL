from .model import *
from experiments.cpa_capacity.banks import sample, scenes
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


@torch.no_grad()
def main(s):
    setup(f"replay{s}")
    params = torch.load(D / f"{s}_params.pt", weights_only=True)
    w, h = restore(s, "B")
    cases = []
    for tag in ["natural", "dev", "paired", "conflict"]:
        a, z, f, g, hist = data(s, tag, w, h)
        psi = make_context(g, hist, params)
        scores = np.load(O / f"{s}_{tag}.npz")
        for i, name in enumerate(names):
            v = params["v"][i].double()
            eff = v[0] + (psi.double() @ v[1:].flatten(1)).reshape(-1, 192, 192)
            x = z if name == "zonly" else f
            check = (
                (z.double() + x.double() @ eff)
                @ a[:, :, 0, 1:].double().transpose(1, 2)
            ) + a[:, None, :, 0, 0].double()
            q = scores[name]
            r = check.cpu().numpy()
            for row, pose in zip(*np.where(q.argmax(-1) != r.argmax(-1))):
                u = np.load(O / f"{tag}_truth.npz")["y"][..., -1].reshape(
                    len(q), -1, 32
                )
                j = int(q[row, pose].argmax())
                k = int(r[row, pose].argmax())
                cases.append(
                    dict(
                        method=name,
                        tag=tag,
                        row=int(row),
                        pose=int(pose),
                        chosen=j,
                        alternative=k,
                        original_gap=float(q[row, pose, j] - q[row, pose, k]),
                        new_gap=float(r[row, pose, j] - r[row, pose, k]),
                        before=float(u[row, pose, j]),
                        after=float(u[row, pose, k]),
                    )
                )
    print(cases)
    (O / f"{s}_replay.json").write_text(json.dumps(cases))


def repeats():
    raw = np.load(D / "fit.npz")
    ids = np.random.default_rng(2537).choice(1024, 128, replace=False)
    with ProcessPoolExecutor(
        6, mp_context=mp.get_context("spawn"), initializer=scenes.init
    ) as pool:
        new = list(
            pool.map(
                sample,
                [
                    (71000 + i, "rotation" if i % 2 == 0 else "translation", None)
                    for i in ids
                ],
                chunksize=2,
            )
        )
    match = {
        k: np.array_equal(raw[k][ids], np.stack([r[k] for r in new]))
        for k in ["hashes", "actions", "rgb", "y", "weak"]
    }
    print(match)
    (O / "repeat.json").write_text(json.dumps(dict(ids=ids.tolist(), match=match)))


if __name__ == "__main__":
    if sys.argv[1] == "repeat":
        repeats()
    else:
        main(int(sys.argv[1]))
