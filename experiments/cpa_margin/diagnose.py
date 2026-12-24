"""Extra replay measurements for binary margins and physical distribution shift."""

from .analyze import *
from mh_peira_svreg.margin import costs, robust, risks, worst_regret
import torch, tarfile


def main():
    torch.set_num_threads(1)
    u = np.concatenate([arr(J / f"{k}_truth.npz")["y"][..., 8] for k in A])
    d = np.concatenate([arr(O / f"{k}_damped.npz")["y"][..., 8] for k in A])
    cu = costs(torch.tensor(u))
    rows = []
    for s in S:
        ref = arr(O / f"{s}_clean.npz")
        y = ref["weak"].astype(float)
        for k in ["original_B"] + K:
            b = ref if k == "original_B" else arr(O / f"{s}_{k}_scores.npz")
            m = b["matched"].reshape(256, 2, 32)
            t = b["tint"].reshape(m.shape)
            v, sel, asg, _ = components(u, m)
            r = torch.tensor(m)
            cert = robust(r, cu, 0.01).numpy()
            assert (cert[:, 0] >= sel).all() and (cert[:, 1] >= asg).all()
            actual = risks(r, cu, 0.05).numpy()
            assert (actual[:, 0] + 1.0e-6 >= sel).all() and (
                actual[:, 1] + 1.0e-6 >= asg
            ).all()
            valid = np.abs(m - t).max((1, 2)) <= 0.01
            vi = choose(u, t).mean(1)
            assert ((u.max(2).mean(1) - vi)[valid] <= cert[valid].sum(1)).all()
            # Bound by achievable oracle, hence no credit merely for unreachable rows.
            oracle = u.max(2).mean(1)
            clipped = np.minimum(oracle, cert.sum(1))
            info = dict(
                mode=k,
                seed=s,
                hard=v.mean(),
                weak=choose(y, m).mean(),
                sharp_floor=(
                    oracle - worst_regret(r, torch.tensor(u), 0.01).numpy()
                ).mean(),
                certified_value=(oracle - clipped).mean(),
                informative=(clipped < oracle).mean(),
                radius_covers_tint=valid.mean(),
                sel_loss=actual[:, 0].mean(),
                asg_loss=actual[:, 1].mean(),
                uniform=u.mean(),
                tint=vi.mean(),
                switch=(m.argmax(2) != t.argmax(2)).mean(),
            )
            if k != "original_B":
                a = b["damped"].reshape(m.shape)
                info.update(
                    damped=choose(d, a).mean(),
                    damped_random=d.mean(),
                    old_choice_new_utility=choose(d, m).mean(),
                    new_choice_old_utility=choose(u, a).mean(),
                    damped_switch=(a.argmax(2) != m.argmax(2)).mean(),
                )
            else:
                info.update(
                    damped="",
                    damped_random="",
                    old_choice_new_utility="",
                    new_choice_old_utility="",
                    damped_switch="",
                )
            rows.append(info)
    table("diagnostics", rows)
    for k in ["original_B", "B", "ordinary", "direct", "CPA", "H"]:
        g = [q for q in rows if q["mode"] == k]
        print(
            k,
            {
                t: round(np.mean([q[t] for q in g]), 5)
                for t, v in g[0].items()
                if t != "mode" and v != ""
            },
        )


if __name__ == "__main__":
    main()
