"""Evaluate the common first actions against the same measured feedback returns."""

from .common import *


def images():
    e = env()
    rgb = np.lib.format.open_memmap(
        R / "successors.npy", mode="w+", shape=(256, 32, 224, 224, 3), dtype="uint8"
    )
    for row, i in enumerate(range(94000, 94256)):
        f = np.load(D / f"pilot_{i}.npz")
        for j, (s, u) in enumerate(
            zip(np.repeat(f["x"], 16, 0), np.tile(f["actions"], (2, 1, 1)))
        ):
            reset(e, s, f["goal"])
            _, v = play(e, u)
            np.testing.assert_allclose(
                v, f["states"].reshape(32, 10, 7)[j, 0], atol=1e-7, rtol=0
            )
            rgb[row, j] = e.render()
    rgb.flush()


@torch.no_grad()
def evaluate(tag):
    receipt("forward_" + tag)
    d = A
    gate = None
    if tag == "lewm":
        d = R / "hf/lewm_import"
    if tag.startswith("lewmS"):
        d = C / f"lewm/single_task/seed{tag[-4:]}/pusht"
    if tag.startswith("hist"):
        d = Path("../repo_sadl/runs/gate2af") / tag[4:] / "exports/pusht"
    if tag.startswith("adapt"):
        d = R / "hf" / tag
    if tag.startswith("ref"):
        d = C / f"intact/single_task/seed{tag[-4:]}/pusht"
    if tag.startswith("short"):
        d = C / "lewm/single_task/seed3072/pusht"
    model = instantiate(json.loads((d / "config.json").read_text())).eval().cuda()
    if tag.startswith("short"):
        f = torch.load(R / (tag + ".pt"), map_location="cpu", weights_only=True)
        sd = f["model"]
        if tag == "short_slow":
            gate = f["gate"].cuda()
    else:
        sd = torch.load(d / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    stats = (
        json.loads((d / "action_stats.json").read_text())
        if (d / "action_stats.json").exists()
        else dict(mean=mean, std=std)
    )
    mm, ss = [np.array(stats[k], dtype="f") for k in ("mean", "std")]
    rgb = np.load(R / "successors.npy", mmap_mode="r")
    res = []
    for row in range(0, 256, 4):
        keys = range(94000 + row, 94000 + row + 4)
        y = np.stack([np.load(R / f"frames_pilot_{i}.npz")["x"] for i in keys])
        a = np.stack([np.load(D / f"pilot_{i}.npz")["actions"] for i in keys])
        z = code(model, y.reshape(-1, 224, 224, 3)).reshape(4, 3, 192)
        x = z[:, :2, None].expand(-1, -1, 16, -1).reshape(128, 1, 192)
        u = (
            torch.tensor((a - mm) / ss, device="cuda")[:, None]
            .expand(-1, 2, -1, -1, -1)
            .reshape(128, 1, 10)
        )
        p = model.predict(x, model.action_encoder(u))
        if gate is not None:
            p = x + gate * p
        p = p.reshape(4, 2, 16, 192)
        t = code(model, rgb[row : row + 4].reshape(-1, 224, 224, 3).copy()).reshape_as(
            p
        )
        g = z[:, 2:, None, :]
        if tag == "ref3072":
            orig = np.stack(
                [np.load(D / f"pilot_{i}.npz")["first"] for i in keys]
            ).reshape(t.shape)
            np.testing.assert_allclose(t.cpu().numpy(), orig, atol=0.002, rtol=0.002)
        diff = lambda v: v - v.mean(2, keepdim=True)
        sq = lambda v: v.square().mean(-1)
        res.append(
            torch.stack(
                [
                    sq(g - p),
                    sq(g - t),
                    sq(p - t),
                    sq(diff(p - t)),
                    sq(diff(t)),
                    sq(diff(p)),
                ],
                -1,
            )
            .cpu()
            .numpy()
        )
    np.save(D / f"forward_{tag}.npy", np.concatenate(res))
    print(tag, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        images()
    for arg in sys.argv[1:]:
        evaluate(arg)
