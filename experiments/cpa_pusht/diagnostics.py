"""Explain selection losses by goal components, separately from training."""

from .analysis import *
from scipy.stats import rankdata


def auc(score, label):
    n = label.sum()
    if n == 0 or n == len(score):
        return np.nan
    return (rankdata(score)[label].sum() - n * (n + 1) / 2) / (n * (len(score) - n))


def main():
    df = pd.read_csv(D / "decisions.csv.gz")
    x = np.load(D / "test_states.npz")["states"]
    moving = np.linalg.norm(x[:, 3, 2:4] - x[:, 2, 2:4], axis=1) > 5
    rows = []
    for (m, h, s), g in df.groupby(["method", "head", "seed"]):
        g = g.sort_values("task")
        rows.append(
            dict(
                method=m,
                head=h,
                seed=s,
                block_xy=np.mean(g.block < 20),
                angle_ok=np.mean(g.angle < np.pi / 9),
                pusher_xy=np.mean(g.agent < 20),
                block_only=np.mean((g.block_hit == 1) & (g.success == 0)),
                joint_hit=np.mean(g.success),
                conditional_success=g.success.sum() / max(g.available.sum(), 1),
                gate_auc=auc(g.gate.to_numpy(), moving),
                cap_loss=np.mean(g.available - g.possible),
                n_moving=moving.sum(),
            )
        )
    pd.DataFrame(rows).to_csv(D / "components.csv", index=False)
    a = pd.read_csv(D / "training.csv")
    t = a.pivot(index=["seed", "step"], columns="method", values="pred")
    assert (
        t.loc[(slice(None), 1), :].max(axis=1) - t.loc[(slice(None), 1), :].min(axis=1)
    ).max() < 1e-6
    v = pd.read_csv(D / "masks.csv")
    out = []
    for s in SEEDS:
        mask = read(D / f"{s}_CPA.json")
        active = mask["trace"] > 1.0e-6
        q = df[(df.seed == s) & (df["head"] == "native")].pivot(
            index="task", columns="method", values="choice"
        )
        out.append(
            dict(
                seed=s,
                active=active,
                trace=mask["trace"],
                weak=mask["weak"],
                same_H1=read(D / f"{s}_H1.json")["sha"] == mask["sha"],
                H1_native_changes=(q.CPA != q.H1).mean(),
                spectral_native_changes=(q.CPA != q.spectral).mean(),
            )
        )
    pd.DataFrame(out).to_csv(D / "activity.csv", index=False)


if __name__ == "__main__":
    main()
