from .probe import *


@torch.no_grad()
def run():
    receive("ceiling")
    d = Data()
    ids = np.r_[np.tile(d.probe, 8), np.tile(d.val, 8)]
    idx = d.offset[ids] + np.random.default_rng(9530).integers(d.l[ids] - 39)
    y = labels(d, idx)
    n = 8 * len(d.probe)
    aux = Auxiliary(d)
    f = torch.cat(
        [
            (shrink(pix(torch.tensor(d.read(i + 35), device="cuda"))) - aux.mu) @ aux.w
            for i in np.array_split(idx, 64)
        ]
    )
    Z = {"ref": f, "ref64": f[:, :64]}
    info = readings(Z, y, n)
    info.update(fit=n, test=len(ids) - n)
    print(info)
    (T / "ceiling.json").write_text(json.dumps(info))


if __name__ == "__main__":
    run()
