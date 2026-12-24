from analysis import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap

ink = "#142c41"
muted = "#53687a"
teal = "#007e72"
blue = "#325dc1"
red = "#b7402b"
gold = "#b77a12"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdccd6",
        "axes.labelcolor": muted,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "figure.dpi": 130,
        "pdf.fonttype": 42,
    }
)


def fig(title, subtitle, cols=2):
    f, ax = plt.subplots(1, cols, figsize=(12.4, 5.4))
    f.subplots_adjust(top=0.76, left=0.09, right=0.97, bottom=0.19, wspace=0.41)
    f.text(0.053, 0.905, title, fontsize=18, weight="bold")
    f.text(0.053, 0.838, subtitle, color=muted, fontsize=11)
    return f, ax


def save(f, name, note):
    f.text(0.053, 0.042, note, color=muted, fontsize=9)
    f.savefig(O / (name + ".png"), dpi=165)
    pdf.savefig(f)
    plt.close(f)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e3eaef", linewidth=0.8)


def bars(ax, names, values, colors):
    y = np.arange(len(names))
    ax.barh(y, values, height=0.62, color=colors)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    for j, t in enumerate(values):
        ax.text(t + 0.85, j, f"{t:.1f}", va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.18)
    grid(ax, "x")


pdf = PdfPages(O / "figures.pdf")
df = pd.read_csv(O / "pilot.csv")
f, (a, b) = fig(
    "How much can a different first action buy?",
    "PushT  /  256 unfiltered pairs, 16 shared prefixes per pair, 50 primitive actions and feedback every five steps",
)
bars(
    a,
    [
        "Idle",
        "Uniform",
        "Reference",
        "Real endpoint",
        "Predicted",
        "Nearest mean",
        "Shared oracle",
        "Pose oracle",
    ],
    [
        100 * df[k].mean()
        for k in (
            "idle",
            "uniform",
            "own",
            "actual",
            "pred",
            "nearest",
            "shared",
            "covered",
        )
    ],
    [muted, muted, blue, gold, gold, muted, teal, teal],
)
a.set_title("A   Success per pose (%)", pad=12)
t = np.array([5, 10, 20, 30, 40, 50])
y = np.array([df[f"coverage_{j}"].mean() for j in t]) * 100
dy = np.array([df[f"needs_{j}"].mean() for j in t]) * 50
for arr, c, name in [
    (y, teal, "Different choices allowed"),
    (y - dy, blue, "One common choice"),
]:
    b.plot(t, arr, "o-", c=c, label=name, lw=2)
b.fill_between(t, y - dy, y, color=teal, alpha=0.12)
b.set_ylim(0, 83)
b.set_xlabel("Deadline in primitive actions")
b.set_title("B   Oracle success by deadline (%)", pad=12)
grid(b)
b.legend(loc="upper left", frameon=False)
save(
    f,
    "support",
    "Oracle bounds apply only to these prefixes and this frozen continuation. Nearest mean uses the proposal set. It is not a visual policy.",
)
# Use the first conflict by generator order to avoid selecting a beautiful case.
i = int(df[df.conflict == 1].id.iloc[0])
case = np.load(E / f"pilot_{i}.npz")
f = plt.figure(figsize=(12.4, 5.8))
f.text(
    0.05,
    0.91,
    "One goal, two starting poses, no shared successful prefix",
    fontsize=17,
    weight="bold",
)
f.text(
    0.05,
    0.85,
    f"First conflicting development pair in generation order  /  {i}     •     Prefixes 1 and 2 are the two reference choices.",
    color=muted,
    fontsize=11,
)
rgb = np.load(V / f"frames_pilot_{i}.npz")["x"]
for j, (im, k) in enumerate(zip(rgb, ["Pose A", "Pose B", "Goal"])):
    ax = f.add_axes([0.045 + 0.188 * j, 0.255, 0.18, 0.48])
    ax.imshow(im)
    ax.set_title(k)
    ax.axis("off")
ax = f.add_axes([0.664, 0.22, 0.298, 0.54])
h = case["hit"]
for row in range(2):
    for j in range(16):
        ix = np.flatnonzero(h[row, j])
        if len(ix):
            k = ix[0]
            v = k * 5 + h[row, j, k]
            ax.scatter(
                v, j, s=63, c=[teal, blue][row], marker=["o", "s"][row], label=None
            )
ax.set_yticks(np.arange(16), np.arange(1, 17), fontsize=8)
ax.set_ylim(15.6, -0.6)
ax.set_xlim(0, 52)
ax.set_ylabel("Prefix ID")
ax.set_xlabel("First success step")
grid(ax)
ax.text(0.02, 1.04, "●  A", color=teal, transform=ax.transAxes, weight="bold")
ax.text(0.28, 1.04, "■  B", color=blue, transform=ax.transAxes, weight="bold")
f.text(
    0.05,
    0.055,
    "No symbol means no hit in 50 actions. The goal image is identical for A and B. A conflict in this finite bank need not persist with more proposals.",
    color=muted,
    fontsize=9,
)
save(f, "example", "")
ep = pd.read_csv(O / "exposure.csv")
f, (a, b) = fig(
    "The starting checkpoints miss the rotation criterion",
    "Each line follows one released checkpoint through 96 exposure updates and 64 common updates. Lower error is better.",
)
for ax, key, label in [
    (a, "rotation", "A   Block rotation"),
    (b, "block", "B   Block translation"),
]:
    for arm, col in [("press", red), ("ordinary", blue)]:
        for s in seeds:
            sub = ep[(ep.arm == arm) & (ep.seed == s)]
            ax.plot(
                [0, 1, 2],
                sub[key],
                "o-",
                color=col,
                alpha=0.68,
                label=(
                    ("High commands" if arm == "press" else "Ordinary")
                    if s == 3072
                    else None
                ),
            )
    ax.set_xticks([0, 1, 2], ["Start", "Exposure", "Washout"])
    ax.set_title(label, pad=12)
    grid(ax)
    ax.set_ylabel("Normalized path error")
a.axhline(0.9, ls="--", color=muted)
a.text(0.05, 0.907, "Acquisition ceiling", fontsize=9, color=muted)
a.set_ylim(0.89, 1.105)
b.legend(loc="best", frameon=False, fontsize=9)
save(
    f,
    "pressure",
    "A failed threshold at the start prevents attributing later failure to acquired information being lost. The readout is refitted at each checkpoint.",
)
fw = pd.read_csv(O / "forward.csv")
f, (a, b) = fig(
    "Accurate action effects can still lead to poor choices",
    "All models rank the same 8,192 branches. The frozen INTACT + SADL reference takes over after the selected prefix.",
)
for name, label, col in [
    ("lewm", "LeWM", ink),
    ("lewmS3072", "LeWM + SADL", gold),
    ("ref3072", "INTACT + SADL", blue),
    ("adapt3072_cpa", "CPA", teal),
    ("hist4200_E", "Early H1", red),
]:
    x = fw[fw.name == name]
    if len(x):
        a.scatter(x.effect_R2, 100 * x.pred, s=64, color=col, label=label)
a.set_xlabel("Centered action-effect R²")
a.set_ylabel("Selected-prefix success (%)")
grid(a)
a.legend(fontsize=8, frameon=False)
a.set_title("A   Example checkpoints", pad=12)
sel = [
    "lewm",
    "lewmS3072",
    "ref3072",
    "adapt3072_cpa",
    "adapt3072_weighted",
    "hist4200_E",
]
names = ["LeWM", "LeWM + SADL", "INTACT + SADL", "CPA", "Weighted", "Early H1"]
for j, name in enumerate(sel):
    q = fw[fw.name == name]
    if q.empty:
        continue
    x = q.iloc[0]
    b.plot([x.pred * 100, x.actual * 100], [j, j], color="#aebdca", lw=2)
    for c, k, l, m in [
        (blue, x.pred, "Predicted", "o"),
        (gold, x.actual, "Realized", "s"),
    ]:
        b.scatter(100 * k, j, color=c, label=l if j == 0 else None, s=47, marker=m)
b.set_yticks(range(len(names)), names)
b.invert_yaxis()
b.set_ylim(6, -0.5)
b.set_xlabel("Selected-prefix success (%)")
b.legend(loc="lower right", frameon=False, ncol=2, fontsize=9)
grid(b, "x")
b.set_title("B   Replace predicted endpoints", pad=12)
save(
    f,
    "forward",
    "Each model uses its own latent distance. Realized scoring is a simulator diagnostic. These models differ in data, training budgets and architectures.",
)
contrast = pd.read_csv(O / "contrasts.csv")
if "direct" in set(contrast.panel):
    f, (a, b) = fig(
        "Does conditional training improve control?",
        "Differences in percentage points across three starting checkpoints. Intervals resample checkpoints and paired evaluation starts.",
    )
    for ax, k, name in [
        (a, "continue", "A   CPA minus continuation"),
        (b, "weighted", "B   CPA minus conflict imitation"),
    ]:
        ax.axvline(0, color="#95a6b0", ls="--")
        keys = ["direct", "cem", "fresh", "joint", "conflict", "expert", "cross"]
        for j, key in enumerate(keys):
            q = contrast[(contrast.panel == key) & (contrast.against == k)]
            if q.empty:
                continue
            x = q.iloc[0]
            col = teal if x.lo > 0 else red if x.hi < 0 else blue
            ax.plot([x.lo, x.hi], [j, j], color=col, lw=2)
            ax.scatter(x.delta, j, color=col, s=40, zorder=5)
            ax.text(
                0.985,
                j,
                f"{x.delta:+.1f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=9,
                backgroundcolor="white",
            )
        ax.set_yticks(
            range(len(keys)),
            [
                "Direct",
                "Pure CEM",
                "Fresh poses",
                "Both poses",
                "Conflict poses",
                "Expert",
                "Cross-goal",
            ],
        )
        ax.invert_yaxis()
        ax.set_title(name, pad=12)
        ax.set_xlabel("Change in success (points)")
        grid(ax, "x")
        ax.set_xlim(-18, 21)
    save(
        f,
        "decisions",
        "Development estimates only. Direct and CEM execute 25 actions per plan. Five-step feedback uses other starts. Conflict poses are a subset of fresh poses.",
    )
if (O / "prefix.csv").exists():
    pr = pd.read_csv(O / "prefix.csv")
    co = pd.read_csv(O / "conditional.csv")
    f, (a, b) = fig(
        "Where does the policy change?",
        "First-block substitution holds the subsequent feedback policy fixed. The same starting poses and goals are used across interventions.",
    )
    keys = ["continue", "actor", "weighted", "cpa"]
    names = ["Continue", "Actor only", "Weighted", "CPA"]
    for j, (ax, part, label) in enumerate(
        [(a, "all", "All pairs"), (b, "conflicts", "Fresh conflicts")]
    ):
        z = pr[pr.part == part].groupby("arm").mean(numeric_only=True).loc[keys]
        for i, (k, c, l) in enumerate(
            [
                ("teacher", muted, "Reference"),
                ("prefix", gold, "Prefix only"),
                ("full", teal, "Full"),
            ]
        ):
            ax.bar(
                np.arange(4) + 0.23 * (i - 1), 100 * z[k], width=0.22, color=c, label=l
            )
        ax.set_xticks(range(4), names)
        ax.set_title(label, pad=12)
        ax.set_ylim(0, z[["teacher", "prefix", "full"]].max().max() * 132)
        grid(ax)
        ax.legend(fontsize=8, frameon=False, ncol=3)
        ax.set_ylabel("Success per pose (%)")
    save(
        f,
        "switch",
        "The continuation is always the 3072 reference in prefix-only rollouts. Full rollouts use each model throughout. This is an intervention on commands.",
    )
f, (a, b) = fig(
    "Most of the learned change is common to both poses",
    "Updates are relative to the matching released policy. The paired command decomposition uses all fresh starts.",
)
co = pd.read_csv(O / "conditional.csv").groupby("arm").mean(numeric_only=True)
keys = ["continue", "actor", "weighted", "cpa"]
names = ["Continue", "Actor only", "Weighted", "CPA"]
v = co.loc[keys].common_share.to_numpy() * 100
for j, q in enumerate(v):
    a.barh(j, q, color=blue, height=0.55)
    a.barh(j, 100 - q, left=q, color=gold, height=0.55)
    a.text(q - 2, j, f"{q:.1f}%", ha="right", va="center", color="white", weight="bold")
a.set_yticks(range(4), names)
a.invert_yaxis()
a.set_xlim(0, 100)
a.set_xlabel("Common share of squared change (%)")
a.set_title("A   Common (blue) and differential (gold)", pad=12)
fe = pd.read_csv(O / "feedback.csv").groupby("arm").mean(numeric_only=True)
bars(
    b,
    ["Release", "Continue", "Vision only", "Other weights", "Full CPA", "Weighted"],
    [
        100 * fe.loc[k, "fresh"]
        for k in ["ref", "continue", "vision", "nonvision", "cpa", "weighted"]
    ],
    [muted, muted, blue, blue, teal, gold],
)
b.set_title("B   Fresh success after swaps (%)", pad=12)
save(
    f,
    "allocation",
    "Vision includes the image encoder and projector. Each swap inserts the specified CPA parameters and buffers into the continued model.",
)
pdf.close()
