"""Generate numerical LaTeX inserts from the saved tables, including every control."""

from .figures import one, data, S, PANELS, J, read, np


def block(key, head, rows):
    out = [
        r"\begin{center}\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"
        + "r" * (len(head) - 1)
        + r"@{}}\toprule",
        " & ".join(head) + r"\\\midrule",
    ]
    for row in rows:
        assert len(row) == len(head)
        out.append(" & ".join(row) + r"\\")
    out.append(r"\bottomrule\end{tabular*}\end{center}")
    (J / f"{key}.tex").write_text("\n".join(out) + "\n")


def fmt(r, k, factor=100):
    return f"{float(r[k])*factor:.2f}" if factor == 100 else f"{float(r[k]):.3f}"


def main():
    names = {
        "A": "Acquisition",
        "B": "Competition",
        "EC": "Early weighted",
        "EF": "Early ordinary",
        "TEC": "Early weighted + H1",
        "TEF": "Early ordinary + H1",
        "H": "H1",
        "F": "Ordinary",
        "C": "Weighted",
        "P": "Protected weighted",
        "Q": "Protected ordinary",
        "D": "Detached",
        "N": "Shuffled pair",
        "W": "Wrong command",
        "Y": "Absolute",
        "S": "Slow SVReg",
        "K": "Pusher only",
        "U": "Patch ordinary",
        "V": "Patch weighted",
        "RF": "Ordinary*",
        "RC": "Weighted*",
        "actions": "Commands",
        "rgb": "RGB cues",
    }
    rows = []
    for k in names:
        t = one("decisions", key=k, rule="switch")
        vis = k not in ("actions", "rgb")

        def score(id):
            return fmt(one("decisions", key=k, rule=id), "success")

        p = one("probes", key=k, panel="probe", layer="Z") if vis else {}
        rows.append(
            [f"{k}   {names[k]}"]
            + [fmt(t, x) for x in ["success", "large", "small"]]
            + [score(x) if vis else "--" for x in ["fixed", "native"]]
            + [fmt(p, x, 1) if vis else "--" for x in ["rotation", "agent", "block"]]
        )
    block(
        "allarms",
        [
            "Visit or intervention",
            "Refit",
            "Large",
            "Small",
            "Fixed",
            "Rollout",
            "Rot.",
            "Push",
            "Block",
        ],
        rows,
    )
    rows = []
    for k in ["H", "F", "C", "RF", "RC", "Q", "P", "S", "Y"]:
        for i, ax in enumerate(PANELS):
            z = one("matched", key=k, axis=ax, kind="score")
            rows.append(
                [k + ("    rotation" if not i else "    translation")]
                + [
                    fmt(z, v)
                    for v in [
                        "success",
                        "regret",
                        "flip",
                        "critical",
                        "both",
                        "value_vs_row_exchange",
                    ]
                ]
                + [
                    fmt(one("matched", key=k, axis=ax, kind=v), "success")
                    for v in ["pose", "control"]
                ]
            )
    block(
        "matchedtable",
        [
            "Arm and axis",
            "Win",
            "Regret",
            "Switch",
            "Conflict",
            "Both",
            "Own",
            "Swap",
            "Random",
        ],
        rows,
    )
    rows = []
    for k in ("C", "F", "RC", "RF", "P", "Q", "N", "W", "D", "Y"):
        rows.append(
            [k + "   " + names[k]]
            + [
                f"{np.mean([float(one('auxiliary',key=k,axis=axis)[v]) for axis in PANELS]):.4f}"
                for v in (
                    "ordinary",
                    "mixed",
                    "basis",
                    "excess",
                    "block",
                    "angle",
                    "goal",
                )
            ]
        )
    block(
        "errortable",
        [
            "Intervention",
            "Action",
            "Mixed",
            "Outside",
            "Inside",
            "Block",
            "Angle",
            "Goal",
        ],
        rows,
    )
    rows = []
    for k, b in [
        ("C", "F"),
        ("C", "H"),
        ("C", "Y"),
        ("RC", "RF"),
        ("RC", "H"),
        ("P", "Q"),
        ("V", "U"),
        ("EC", "EF"),
        ("TEC", "TEF"),
    ]:
        r = one("changes", key=k, ref=b)

        def eff(m):
            q = one("contrasts", key=k, ref=b, measure=m)
            return f"{float(q['estimate'])*100:+.2f}"

        q = one("contrasts", key=k, ref=b, measure="natural")
        ints = lambda x: "[" + ", ".join(fmt(q, j) for j in x) + "]"
        rows.append(
            [
                k + " vs " + b,
                r["wins"],
                r["harm"],
                eff("natural"),
                ints(["lo", "hi"]),
                ints(["sim_lo", "sim_hi"]) if q.get("sim_lo") else "--",
                eff("matched"),
                eff("native"),
            ]
        )
    block(
        "effecttable",
        [
            "Pair",
            "Gains",
            "Harms",
            "Refit",
            "Pointwise",
            "Simultaneous",
            "Paired",
            "Rollout",
        ],
        rows,
    )
    rows = []
    for k in ("C", "F"):
        r = [read(J / f"{s}_replay.json")[k] for s in S]
        rows.append(
            [names[k]]
            + [
                f"{np.mean(x):.5f}"
                for x in [
                    [float(one("training", key=k)["feature_grad"])],
                    [p["first"]["encoder"] for p in r],
                    [p["second"]["encoder"] for p in r],
                    [p["aux_encoder"] for p in r],
                ]
            ]
        )
    block(
        "gradtable",
        [
            "Arm",
            "Feature budget",
            "Encoder step 1",
            "Encoder step 2",
            "Auxiliary step 3",
        ],
        rows,
    )


if __name__ == "__main__":
    main()
