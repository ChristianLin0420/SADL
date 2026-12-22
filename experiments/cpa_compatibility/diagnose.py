"""Audit the unaltered fitted maps, including suppression of the contextual block."""

from .model import *
from experiments.cpa_capacity.cert import bounds


@torch.no_grad()
def main(s):
    setup(f"diagnose{s}")
    params = torch.load(D / f"{s}_params.pt", weights_only=True)
    w, h = restore(s, "B")
    records = {}
    for tag in ["natural", "paired", "conflict"]:
        a, z, f, g, hist = data(s, tag, w, h)
        psi = make_context(g, hist, params)
        v = params["v"][names.index("scene_context")]
        score = lambda x: (x @ a[:, :, 0, 1:].transpose(1, 2)) + a[:, None, :, 0, 0]
        global_part = z + f @ v[0]
        records[tag] = score(global_part).cpu().numpy()
        records[tag + "_wrong"] = (
            score(
                global_part + f @ (psi.roll(1, 0) @ v[1:].flatten(1)).view(-1, 192, 192)
            )
            .cpu()
            .numpy()
        )
    y = np.load(O / "conflict_truth.npz")["y"][..., 8].astype(bool)
    i, j, k = np.where(y[:, 0, :, None] & y[:, 1, None, :])
    m = a[:, :, 0].double()
    diff = m[i, j] - m[i, k]
    vals = diff[:, :1] + (z[i].double() * diff[:, None, 1:]).sum(2)
    norm = (diff[:, 1:] @ projection(w["C"])).norm(dim=1)
    witness = dict(ix=i, a=j, b=k)
    for tag, src in [("h", f), ("z", z)]:
        l, r = (src[i].double() * norm[:, None, None]).unbind(1)
        lo, hi = bounds(l, -r, vals[:, 0], -vals[:, 1], 0.25)
        assert (hi - lo).abs().max() < 1.0e-6
        witness[tag + "_hi"] = hi.cpu().numpy()
        witness[tag + "_lo"] = lo.cpu().numpy()
    np.savez_compressed(
        O / f"{s}_factors.npz",
        f=f.cpu().numpy(),
        z=z.cpu().numpy(),
        m=m.float().cpu().numpy(),
        C=w["C"].cpu().numpy(),
        psi=psi.cpu().numpy(),
        **witness,
        **records,
    )
    print("export finished")


if __name__ == "__main__":
    main(int(sys.argv[1]))
