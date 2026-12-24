from plots import *


def main():
    m = pd.read_csv(O / "motion.csv.gz")
    m = m[(m.root < 256) & (m.step == 100) & (m.effect == "action")].copy()
    m["fit"] = m.root % 3
    g = m.groupby(["fit", "horizon", "axis"])[["err", "energy"]].sum()
    g["r2"] = 1 - g.err / g.energy
    h = g.groupby(["horizon", "axis"]).r2.agg(["mean", "std"])
    f, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    f.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.24, wspace=0.42)
    ax = axes[0]
    for key, label, c in [
        ("arm", "Pusher", blue),
        ("block", "Block", green),
        ("circle", "Angle", orange),
    ]:
        v = h.xs(key, level=1)
        x = [5, 15, 25]
        ax.errorbar(x, v["mean"], v["std"], color=c, marker="s", capsize=4, ms=4)
        ax.text(26, v["mean"].iloc[-1], label, va="center", color=c)
    ax.set_xlim(3, 33)
    ax.set_xticks(x)
    ax.axhline(0, ls="--", color=gray)
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylabel("Action-effect R²")
    ax.set_xlabel("Physical steps from start")
    ax.set_title("A    Can the forecast track action effects?")
    ax = axes[1]
    a = pd.read_csv(O / "attribution.csv")
    v = a[a.heldout].groupby("method").success.sum()
    lab = {
        "forecast": "Forecast",
        "mean": "Mean residual",
        "action": "Action residual",
        "arm": "Pusher subspace",
        "block": "Block translation",
        "circle": "Angle subspace",
        "actual": "All residuals",
    }
    for k, (key, label) in enumerate(lab.items()):
        val = v[key]
        ax.barh(k, val, color=green if key == "actual" else gray, height=0.62)
        ax.text(val + 0.5, k, str(val), va="center")
    ax.axvline(52, ls="--", color=orange)
    ax.set_yticks(range(len(lab)), list(lab.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 61)
    ax.set_xlabel("Successes out of 60   /   host 52")
    ax.set_title("B    Replace forecast errors with hindsight")
    save(
        f,
        "What is missing from the forecast?",
        "PushT   /   A  256 natural roots, 16 commands each, mean ± 1 SD across 3 fits   /   B  60 held-out roots, simulator access for diagnosis only   /   2 × L20Y",
        "physical",
    )


if __name__ == "__main__":
    main()
