"""Physical sequence identity vs transform index, and loss of reachable successes."""

from .report import *

rows = []
for tag, a in zip(["train", "selection", "shift"], np.split(q, [512, 768])):
    y = own(a.reshape(1, -1, 16)).reshape(len(a), 2, 8)
    c = masks(a)["conflict"]
    h = masks(y)["conflict"]
    rows.append(
        dict(
            split=tag,
            common_conflict=c.sum(),
            both_solvable=((y.max(2).min(1) > 0) & c).sum(),
            also_transform_conflict=(h & c).sum(),
            transform_conflicts=h.sum(),
            deployable=y.max(2).mean(),
            shared_transform=y.mean(1).max(1).mean(),
            shared_sequence=a.mean(1).max(1).mean(),
            all_actions=a.max(2).mean(),
        )
    )
write("availability", rows)
new = truth[:, 300:]
rows = []
for i, s in enumerate(seeds):
    for j in range(8):
        v = new[i, :, j]
        r = new[i, :, 0]
        rows.append(
            dict(
                seed=s, action=j, rate=v.mean(), gain=(v > r).sum(), lost=(v < r).sum()
            )
        )
write("actions", rows)
