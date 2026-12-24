"""Check whether improvement occurs at the conditional decision."""

from analysis import *


def paired(p, q):
    delta = (p - q) * 100
    idx = np.random.default_rng(74229).integers(len(p), size=(10000, len(p)))
    lo, hi = np.percentile(delta[idx].mean(1), [2.5, 97.5])
    return delta.mean(), lo, hi


rows = []
for part in ["pilot", "fit", "fresh"]:
    if not (O / f"{part}.csv").exists():
        continue
    a = pd.read_csv(O / f"{part}.csv")
    for key, control in [
        ("covered", "shared"),
        ("covered", "own"),
        ("nearest", "own"),
        ("actual", "pred"),
        ("own", "swapped"),
        ("own", "uniform"),
        ("pred", "own"),
        ("own", "end"),
    ]:
        delta, lo, hi = paired(a[key].to_numpy(), a[control].to_numpy())
        rows.append(
            dict(part=part, key=key, control=control, delta=delta, lo=lo, hi=hi)
        )
write("bank_contrasts", rows)
if not (O / "fresh.csv").exists():
    sys.exit()
m = json.loads(
    (
        V / "hf/checkpoints/intact/single_task/seed3072/pusht/action_stats.json"
    ).read_text()
)
norm = lambda v: (v - m["mean"]) / m["std"]
f = np.load(O / "fresh_hits.npz")
a = norm(f["actions"])
wins = f["hits"].any(-1)
conf = wins.any(-1).all(1) & ~wins.all(1).any(1)
distance = ((a[:, None] - a[:, :2, None]) ** 2).mean((-1, -2))
j = np.where(wins, distance, np.inf).argmin(2)
target = a[np.arange(len(a))[:, None], j].reshape(-1, 2, 10)
diff = lambda v: v[:, 1] - v[:, 0]
tests = dict(diagnostics())
rows = []
split_rows = []
for (s, k), d in tests.items():
    if k.startswith("exp"):
        continue
    u = norm(d["a"][:512, 0]).reshape(-1, 2, 10)
    ref = norm(tests[s, "ref"]["a"][:512, 0]).reshape(-1, 2, 10)
    delta = diff(u)[conf]
    goal = diff(target)[conf]
    score = lambda x: np.square(x).mean()
    mid = score((u - target)[conf].mean(1))
    gap = score(delta - goal)
    point = score((u - target)[conf])
    assert np.isclose(mid + gap / 4, point)
    x = u - ref
    pivot = score(x.mean(1))
    effect = score(diff(x)) / 4
    rows.append(
        dict(
            seed=s,
            arm=k,
            point=point,
            mid=mid,
            contrast=gap,
            align=(delta * goal).mean() / np.sqrt(score(delta) * score(goal)),
            amplitude=np.sqrt(score(delta) / score(goal)),
            common_change=pivot,
            differential_change=effect,
            common_share=pivot / (pivot + effect) if pivot + effect else 0,
        )
    )
    if k not in ["ref", "cpa", "weighted", "continue", "actor"]:
        continue
    path = E / f"prefix_{s}_{k}.npy"
    if not path.exists():
        continue
    y = d["hit"][:512].any(1).reshape(-1, 2)
    b = wins[:, [0, 1], [0, 1]]
    p = np.load(path).any(-1).reshape(-1, 2)
    for key, ix in [
        ("all", np.ones(len(conf), bool)),
        ("conflicts", conf),
        ("other", ~conf),
    ]:

        def rate(v):
            return v[ix].mean()

        split_rows.append(
            dict(
                seed=s,
                arm=k,
                part=key,
                teacher=rate(b),
                prefix=rate(p),
                full=rate(y),
                first=rate(p) - rate(b),
                later=rate(y) - rate(p),
            )
        )
write("conditional", rows)
if split_rows:
    write("prefix", split_rows)
# Each pose shares its candidate list with its partner. A first-action effect
# under common feedback is a valid intervention on these starts only.
