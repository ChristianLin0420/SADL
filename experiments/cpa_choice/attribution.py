"""Post hoc endpoint substitutions. These use future information."""

from analyze import *


def run():
    rows = []
    dec = {j: np.load(B / f"decoder{j}_100.npz") for j in range(9501, 9504)}
    for i in range(256):
        a = np.load(B / f"root{i}.npz")
        s = int(a["s"])
        pred = a["pred"][0, :, -1].astype(float)
        end = a["actual"][0]
        goal = a["goal"]
        e = end - pred
        h = a["hits"][0] > 0
        k = int(a["idx"][0])
        delta = e - e.mean(0)
        D = dec[s]["D"]
        for label, J in [
            ("forecast", 0),
            ("mean", e.mean(0)),
            ("action", delta),
            ("actual", e),
            ("arm", D[:, :2]),
            ("block", D[:, 2:4]),
            ("circle", D[:, 4:]),
            ("both", D),
        ]:
            if label in ["arm", "block", "circle", "both"]:
                U = np.linalg.qr(J)[0]
                J = e @ U @ U.T
            score = np.square(pred + J - goal).sum(-1)
            choice = score.argmin()
            rows.append(
                dict(
                    root=i,
                    seed=s,
                    method=label,
                    heldout=i // 6 % 4 == 3,
                    success=int(h[choice]),
                    host=int(h[k]),
                    rescue=int(h[choice] and not h[k]),
                    loss=int(h[k] and not h[choice]),
                    choice=choice,
                    ratio=np.square(delta).sum() / np.square(e).sum(),
                )
            )
    f = pd.DataFrame(rows)
    f.to_csv(O / "attribution.csv", index=False)
    print(f[f.heldout].groupby("method")[["success", "host", "rescue", "loss"]].sum())
    print(
        f.groupby("method")[["success", "host", "rescue", "loss"]].sum(), f.ratio.mean()
    )


if __name__ == "__main__":
    run()
