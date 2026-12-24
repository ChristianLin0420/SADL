from analyze import *


def main():
    u, l = basics()
    stats = []
    for s in [*range(7520, 7524), *range(7530, 7534)]:
        mx = np.load(O / f"{s}_scores.npz")
        v = np.load(O / f"{s}_witness.npz")
        good = v["h_lo"] > 0.02
        eligible = good & (v["z_hi"] <= 0.02)
        post = v["h_post"] > 0.02
        before = v["prior"] > 0.02
        h = np.array(
            [
                chosen(u["dev"], mx[k + "_dev"].reshape(256, 2, 32))
                for k in ["CPA", "direct"]
            ]
        )
        ns = np.array([mx[k + "_natural"].argmax(1) for k in ["CPA", "direct"]])
        ms = np.array([mx[k + "_dev"].argmax(1) for k in ["CPA", "direct"]])
        a = read(f"{s}_sweep.json")
        gain = lambda k: np.mean(a["B"][k]) - np.mean(a["A"][k])
        stats.append(
            dict(
                seed=s,
                h_unique=int(eligible.sum()),
                h_exclusive_actual=int((post & eligible).sum()),
                new=int((post & ~before).sum()),
                lost=int((~post & before).sum()),
                kept=int((post & before).sum()),
                natural_changed=int((ns[0] != ns[1]).sum()),
                matched_changed=int((ms[0] != ms[1]).sum()),
                matched_event_changed=int((h[0] != h[1]).sum()),
                orientation_rise=gain("rotation"),
                agent_rise=gain("agent"),
                qualified=int(
                    np.mean(a["A"]["rotation"]) <= 0.9
                    and gain("rotation") >= 0.1
                    and gain("agent") <= 0.05
                ),
            )
        )
    tab("attribution", stats)
    records = []
    for tag, y in dict(**u, random=get("natural")["outcomes"][:, 32:, 9]).items():
        records.append(dict(panel=tag, uniform=y.mean(), oracle=y.max(-1).mean()))
    tab("support", records)


if __name__ == "__main__":
    main()
