"""Earlier H1 and SVReg backbone diagnostics on the exact same intervention outcomes."""

from .report import *

rows = []
for k, label in enumerate(labels):
    for seed in (4200, 4201, 4202):
        for arm in ["A", "E"]:
            tab = np.load(W / f"hist{seed}_{arm}_{k}.npz")
            y = tab["y"].astype(float)
            assert np.array_equal(get(3072, k, "test")["y"], y)
            for dom, sl in [("native", slice(0, 1024)), ("paired", slice(1024, None))]:
                for key in ["base", "cpa", "ordinary"]:
                    s = tab[key][sl]
                    t = y[sl]
                    hit = chosen(t, s)
                    rows.append(
                        dict(
                            menu=label,
                            seed=seed,
                            backbone=arm,
                            domain=dom,
                            method=key,
                            success=hit.mean(),
                            soft=expected(t, s).mean(),
                            flips=(s.argmax(1) != tab["base"][sl].argmax(1)).sum(),
                            delta=hit.mean() - chosen(t, tab["base"][sl]).mean(),
                        )
                    )
write("backbones", rows)
