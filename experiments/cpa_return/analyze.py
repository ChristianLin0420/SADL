from .report import *


def probe():
    rows = []
    for a in ["mse", "rank", "action", "cpa", "setloss", "conditional", "frozen"]:
        old = runs(a, "paireds")[:, 512:]
        for tag in ["base", "light", "swap", "unguided"]:
            x = (
                old
                if tag == "base"
                else np.stack(
                    [cat("probe{}.npz", tag + a + "_" + str(s)) for s in seeds]
                )
            )
            y = (
                Q
                if tag != "unguided"
                else np.broadcast_to(
                    cat("probe{}.npz", "unguided").reshape(256, 2, 16).astype(float),
                    Q.shape,
                )
            )
            results = test(x.reshape(Q.shape), y)
            ix = own(x).argmax(-1)
            yt = own(y.reshape(3, -1, 16))
            results.update(
                success=val(yt, ix).mean(1),
                flip=(ix != own(old).argmax(-1)).mean(1),
                ceiling=yt.max(-1).mean(1),
                ref=yt[..., 0].mean(1),
            )
            rows += per(results, a, variant=tag)
    write("robustness", rows)
    rows = []
    for t in ["start", "ordinary_96", "press_96", "ordinary_160", "press_160"]:
        x = stack("reader{}.npz", t)[:, 256:]
        r = test(x, Q)
        r["success"] = val(
            own(Q.reshape(3, -1, 16)), own(x.reshape(3, -1, 16)).argmax(-1)
        ).mean(1)
        rows += per(r, t)
    write("readers", rows)


def effects():
    rows = []
    cal = []
    for a in [
        "cpa",
        "mse",
        "frozen",
        "setloss",
        "rank",
        "common",
        "conditional",
        "action",
        "shuffle",
    ]:
        for k in ["train", "selection", "shift"]:
            y = dict(zip(["train", "selection", "shift"], np.split(q, [512, 768])))[k]
            null = np.ptp(y[:, 0] - y[:, 1], axis=-1) / 2
            if k == "train":
                if a == "cpa":
                    rows.append(
                        dict(method="blind", split=k, B=null.mean(), zeroSavings=0)
                    )
                continue
            s = runs(a, "paireds").reshape(3, 512, 2, 16)[
                :, slice(0, 256) if k == "selection" else slice(256, None)
            ]
            B = np.ptp((s[:, :, 0] - s[:, :, 1]) - (y[:, 0] - y[:, 1]), axis=-1) / 2
            for label, m in [("all", np.ones(256, bool)), *masks(y).items()]:
                rows.append(
                    dict(
                        method=a,
                        split=k,
                        subset=label,
                        B=B[:, m].mean(),
                        zeroSavings=null[m].mean() - B[:, m].mean(),
                        interaction=np.ptp(s[:, :, 0] - s[:, :, 1], axis=-1)[
                            :, m
                        ].mean()
                        / 2,
                    )
                )
        score = runs(a, "reals")[:, 300:]
        t = truth[:, 300:]
        ix = choose(score, 0)
        obs = val(t, ix) - t[:, :, 0]
        pred = score.max(-1) - score[:, :, 0]
        for i, sel in enumerate(np.array_split(np.argsort(pred.flatten()), 5)):
            u = obs.flatten()[sel]
            cal.append(
                dict(
                    method=a,
                    quintile=i + 1,
                    predicted=pred.flatten()[sel].mean(),
                    realized=u.mean(),
                    wins=(u > 0).sum(),
                    lost=(u < 0).sum(),
                    n=len(sel),
                )
            )
    write("budget", rows)
    write("calibration", cal)


def repeat():
    rec = []
    for g in (0, 1):
        for i in range(99000 + g, 99256, 8):
            b = np.load(W / f"repeat{g}/{i}.npz")
            f = np.load(W / f"roots/{i}.npz")
            rec.append(
                dict(
                    root=i,
                    disagree=(f["hit"].any(-1) != b["hit"].any(-1)).sum(),
                    time_mismatch=(f["hit"] != b["hit"]).sum(),
                    end_max=abs(f["end"] - b["end"]).max(),
                )
            )
    write("repeat", rec)


def official():
    rows = []
    details = []
    for i, s in enumerate(seeds):
        for a, mode in [
            ("cpa", "direct"),
            ("setloss", "direct"),
            ("cpa", "raw"),
            ("setloss", "margin"),
        ]:
            tag = f"{s}_{a}_{mode}"
            rec = [
                json.loads(l)
                for l in (W / "eval" / f"{tag}.jsonl").read_text().splitlines()
            ]
            assert len(rec) == 3
            if mode == "direct":
                cache = np.load(W / f"direct_{s}_{a}.npz")["real"][:300].argmax(1)
            else:
                cache = choose(
                    runs(a, "reals")[i, :300], 0.4 if mode == "margin" else 0
                )
            for j, h in enumerate([0, 1, 42]):
                sl = slice(100 * j, 100 * j + 100)

                def read(d):
                    ep = json.loads((d / "evaluation.txt.json").read_text())["episodes"]
                    assert len(ep) == 100
                    np.testing.assert_array_equal(
                        [(e["episode"], e["start_step"]) for e in ep],
                        np.load(W / "index.npy")[sl],
                    )
                    return np.array([bool(e["success"]) for e in ep])

                y = read(W / "eval" / f"{tag}_seed{h}")
                ref = read(W.parent / "verified/run" / f"sadl{s}_seed{h}")
                assert np.array_equal(ref, off[i, sl])
                act = np.array(rec[j]["ix"])
                fast = val(truth[i, sl], act)
                rows.append(
                    dict(
                        seed=s,
                        eval_seed=h,
                        method=a,
                        mode=mode,
                        release=ref.sum(),
                        success=y.sum(),
                        gain=(y > ref).sum(),
                        lost=(y < ref).sum(),
                        switched=(act != 0).sum(),
                        choice_disagree=(act != cache[sl]).sum(),
                        replay_disagree=(y != fast).sum(),
                        batch_ms=rec[j]["elapsed"] * 1000,
                    )
                )
                for l in range(100):
                    details.append(
                        dict(
                            seed=s,
                            eval_seed=h,
                            method=a,
                            mode=mode,
                            slot=l,
                            ref=int(ref[l]),
                            success=int(y[l]),
                            choice=act[l],
                            cached=cache[sl][l],
                            replay=int(fast[l]),
                        )
                    )
    write("official", rows)
    write("slots", details)


if __name__ == "__main__":
    for what in sys.argv[2:]:
        globals()[what]()
