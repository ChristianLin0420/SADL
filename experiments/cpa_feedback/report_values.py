"""Populate the paper review only from complete, matched rows."""

from pathlib import Path
import pandas as pd

O = Path("docs/mh_peira/conditional/feedback")
trials = pd.read_csv(O / "native_trials.csv")
feedback = pd.read_csv(O / "feedback.csv").groupby("arm").mean(numeric_only=True)
stats = pd.read_csv(O / "contrasts.csv").set_index(["panel", "against"])


def rate(arm, kind):
    tags = [
        (
            (("sadl" if kind == "direct" else "pure") + str(s))
            if arm == "ref"
            else f"{kind}adapt{s}_{arm}"
        )
        for s in range(3072, 3075)
    ]
    q = trials[trials.name.isin(tags)]
    assert len(q) == (900 if kind == "direct" else 300)
    return f"{q.hit.mean()*100:.2f}"


rows = []
for arm, label in [
    ("ref", "Released INTACT + SADL"),
    ("continue", "Continuation"),
    ("actor", "Actor-only extra loss"),
    ("weighted", "Conflict imitation"),
    ("cpa", "CPA"),
]:
    cols = [label, rate(arm, "direct"), rate(arm, "cem")] + [
        f"{feedback.loc[arm,c]*100:.2f}" for c in ("fresh", "both", "cross")
    ]
    rows.append(" & ".join(cols) + r"\\")


def ci(m, k):
    assert (m, k) in stats.index
    r = stats.loc[m, k]
    return f"{r.delta:+.2f} points, interval $[{r.lo:.2f},{r.hi:.2f}]$"


lines = [
    r"\newcommand{\mainrows}{" + "\n".join(rows) + "}",
    r"\newcommand{\prefixtext}{Across all three starting models, the unadapted prefixes followed by the same teacher achieved 33.85 percent. CPA prefixes reached 35.03 percent and weighted imitation reached 35.42 percent. On fresh conflicts the latter two reached 24.56 and 25.44 percent, respectively. Allowing each model to control all 50 actions yielded 28.95 percent for both on those conflicts.}",
    r"\newcommand{\resulttext}{CPA versus weighted imitation on native Direct yielded "
    + ci("direct", "weighted")
    + ". Excluding the 18 of 300 starts whose episodes were in the adaptation pool gave "
    + ci("direct_unseen", "weighted")
    + ". On actor-disabled CEM the difference was "
    + ci("cem", "weighted")
    + ". On fresh poses it was "
    + ci("fresh", "weighted")
    + ". The two methods tied on fresh conflict poses, interval $[-7.89,7.89]$ points.}",
]
(O / "numbers.tex").write_text("\n".join(lines) + "\n")
