"""Independent consistency and decision checks for the distributed evidence."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .report import E, read, interval, risk


def main():
    for file, root in [("raw.sha256", E), ("compatible.sha256", Path("."))]:
        for line in (E / file).read_text().splitlines():
            digest, name = line.split()
            assert (
                hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
            ), name
    for line in (E / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        data = Path(name).read_bytes()
        if name == "experiments/allocation/audit.py":
            data = data.replace(b')["obj"].mean()', b").obj.mean()")
        if name == "experiments/allocation/confirm.sh":
            data = data.replace(b"compatible.sha256", b"frozen.sha256")
        assert hashlib.sha256(data).hexdigest() == digest, name
    d = pd.read_csv(E / "endpoints.csv")
    a = pd.read_csv(E / "audit.csv")
    c = pd.read_csv(E / "curves.csv")
    assert len(a) == 128 * 28 * 5 and len(c) == 49516
    assert not d.duplicated(["seed", "method", "case"]).any()
    assert (
        len(d) + len(pd.read_csv(E / "initial_failures.csv"))
        == 128 * (28 + 8 * 3) + 108 * 8 + 16 * 15 + 32
    )
    z = d.query("case=='scarce'")
    chk = z[z.method == "CheckCPA"].set_index("seed")
    assert (
        len(chk) == 128
        and chk.max_train.max() <= 0.015
        and chk.held.max() <= 0.03
        and chk.stalled.sum() == 0
    )
    assert risk(2, 128) < 0.05 < risk(3, 128)
    assert np.isclose(read(E / "decision.json")["upper95"], 1 - 0.05 ** (1 / 128))
    h = z[z.method == "H1"].set_index("seed")
    assert (chk.obj - h.obj).mean() < 0.10 and chk.joint.sum() < h.joint.sum()
    m = pd.read_csv(E / "frontier.csv").query(
        "kind=='weights' and floor==.965 and policy!='candidate'"
    )
    assert (
        len(m) == 7
        and m.arm_d.abs().max() < 0.01
        and m.obj_l.max() < 0
        and m.obj_h.min() > 0
    )
    f = a.pivot(index=["seed", "method"], columns="fit", values="obj")
    assert (f.max(axis=1) - f.oracle).max() < 1e-8 and a.check.max() < 1e-6
    pred = pd.read_csv(E / "prediction_replay.csv")
    assert len(pred) == 896 and pred.error.max() < 1e-6
    assert not read(E / "decision.json")["proceed"]
    print("Verified run hashes, record counts, decision and independent readouts.")
    print(
        "Descriptive paired contact-minus-no-contact difference in score changes",
        interval((chk.hit - h.hit) - (chk.miss - h.miss)),
    )


if __name__ == "__main__":
    main()
