"""Descriptive physical-coordinate stress check. Only earlier training branches."""

import csv, hashlib, numpy as np, sys
from pathlib import Path

D = Path(__file__).resolve().parent
W = Path(sys.argv[1])
sums = {
    k: v
    for v, k in (
        l.split()
        for l in (D.parent / "escape/manifest.sha256").read_text().splitlines()
    )
}


def features(x):
    return np.concatenate(
        [x[..., :4], np.sin(x[..., 4:5]), np.cos(x[..., 4:5])], axis=-1
    ).astype(float)


def read(k):
    data = []
    for i in range(64 * (k + 1)):
        file = f"blocks/{k}_{i:03d}.npz"
        assert hashlib.sha256((W / file).read_bytes()).hexdigest() == sums[file]
        with np.load(W / file) as v:
            x = features(v["x"])
            y = features(v["st"].reshape(16, -1, 7))
            u = v["a"].astype(float)
            if k:
                assert np.array_equal(u[::2], u[1::2])
            phi = np.concatenate(
                [u.mean(2), (u[:, :, :12].mean(2) - u[:, :, 12:].mean(2))], 2
            )
            data.append((x, y, phi - phi.mean(1, keepdims=True)))
    return tuple(np.concatenate(z) for z in zip(*data))


def moments(d):
    x, y, a = d
    a = a / np.sqrt((a * a).mean((0, 1))) / 2
    a = np.concatenate([np.ones_like(a[:, :, :1]), a], 2)
    x = (x - x.mean(0)) / x.std(0)
    y = (y - y.mean((0, 1))) / y.std((0, 1))
    return np.einsum("bi,bnj,bnk->kij", x, y, a) / y.shape[0] / y.shape[1]


def analyse(c):
    angle = np.arange(4096) * np.pi / 4096
    w = np.stack([np.cos(angle), np.sin(angle)], 1)
    joint = np.sum(np.einsum("qi,kij,qj->qk", w, c, w) ** 2, axis=1)
    m = sum(v @ v.T + v.T @ v for v in c) / 2
    op = ((w @ m) * w).sum(1)
    best = joint.argmax()
    peaks = np.where((joint > np.roll(joint, 1)) & (joint >= np.roll(joint, -1)))[0]
    bad = [i for i in peaks if w[i, 1] ** 2 < 0.5 and joint[i] < joint[best] - 1e-6]
    return dict(
        peaks=len(peaks),
        joint_object=w[best, 1] ** 2,
        open_object=w[op.argmax(), 1] ** 2,
        weaker_arm_peak=int(bool(bad) and w[best, 1] ** 2 > 0.5),
        best_joint=joint.max(),
        joint_at_open=joint[op.argmax()],
        open_upper=op.max(),
    )


def run():
    out = []
    for k, name in enumerate(["native", "paired"]):
        d = read(k)
        for part in ["full", "first", "second"]:
            idx = {
                "full": slice(None),
                "first": slice(0, len(d[0]) // 2),
                "second": slice(len(d[0]) // 2, None),
            }[part]
            mat = moments([t[idx] for t in d])
            for channel, sl in [
                ("all", slice(None)),
                ("action", slice(1, None)),
                ("passive", slice(0, 1)),
            ]:
                for i in range(2):
                    for j, obj in enumerate(["x", "y", "sin", "cos"], 2):
                        c = mat[sl][:, [i, j]][:, :, [i, j]]
                        out.append(
                            dict(
                                bank=name,
                                part=part,
                                channel=channel,
                                pusher="xy"[i],
                                block=obj,
                                **analyse(c),
                            )
                        )
    with (D / "archive.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    for typ in ["all", "action", "passive"]:
        for part in ["full", "first", "second"]:
            t = [v for v in out if v["part"] == part and v["channel"] == typ]
            print(
                typ,
                part,
                "multiple maxima",
                sum(v["peaks"] > 1 for v in t),
                "weaker arm peak",
                sum(v["weaker_arm_peak"] for v in t),
                "object best",
                sum(v["joint_object"] > 0.5 for v in t),
            )


if __name__ == "__main__":
    run()
