"""Post-hoc restriction to nonzero commands and compact decision export."""

from .analysis import *


def main():
    d = pd.read_csv(A / "decisions.csv.gz")
    bank = dict(np.load(D / "test_truth.npz"))
    y = bank["outcomes"]
    truth = y[:, :32, 9]
    motion = distances(y[:, :32], bank["initial"][:, None])[..., 3] > 5
    hit = truth[:, 1:]
    ix = np.arange(T)
    results = []
    for s in SEEDS:
        for key in METHODS + ["actions", "rgb"]:
            q = np.load(D / f"{s}_{key}.npz")["score"][:, :32]
            sw, ct = q[:, :, 0], q[:, :, 3]
            c = ct.argmax(1)
            b = sw.argmax(1)
            delta = truth[ix, b] - truth[ix, c]
            gn = q[:, 1:, 12]
            m = motion[:, 1:]
            k = m.sum(1)
            auc = ((rankdata(gn, axis=1) * m).sum(1) - k * (k + 1) / 2) / np.where(
                (k > 0) & (k < 31), k * (31 - k), np.nan
            )
            results.append(
                dict(
                    method=key,
                    seed=s,
                    idle_ct=(c == 0).mean(),
                    idle_sw=(b == 0).mean(),
                    from_idle=(delta * (c == 0)).mean(),
                    from_others=(delta * (c != 0)).mean(),
                    nonidle_ct=hit[ix, ct[:, 1:].argmax(1)].mean(),
                    nonidle_sw=hit[ix, sw[:, 1:].argmax(1)].mean(),
                    nonidle_possible=hit.max(1).mean(),
                    motion_auc=np.nanmean(auc),
                    motion_starts=np.isfinite(auc).sum(),
                    biggest_gap=np.abs(q[:, :, 0] - q[:, :, 3]).mean(),
                )
            )
    pd.DataFrame(results).to_csv(A / "ablation.csv", index=False)
    df = d.pivot(index=["seed", "task"], columns=["method", "rule"], values="choice")
    np.savez_compressed(
        A / "choices.npz",
        choices=df.to_numpy(dtype=np.uint8),
        columns=np.array(df.columns.tolist()),
        episode=np.array(read("tasks.json")["episodes"])[-T:],
    )
    np.savez_compressed(A / "endpoints.npz", **bank)


if __name__ == "__main__":
    main()
