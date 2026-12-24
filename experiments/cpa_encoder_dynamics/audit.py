from pathlib import Path
from .mechanism import *
import sys, hashlib


def audit():
    X = pd.DataFrame(sum([read(O / f"{s}_null.json") for s in range(7540, 7544)], []))
    assert len(X) == 1536 and abs(X["drop"] - X.shrink - X["align"]).max() < 2.0e-6
    save(X, "null")
    u = X.groupby(["kind", "mode"])[
        ["drop", "shrink", "align", "targetdot", "norm"]
    ].mean()
    print(u)
    save(u.reset_index(), "null_stats")
    x = X.pivot(index=["seed", "k", "kind", "i"], columns="mode", values="drop")
    print("matched over zero", (x.matched - x.zero).mean(), (x.matched > x.zero).mean())
    a = x.groupby("seed").mean()
    print(a)
    for f, n in [
        ("score_*.json", 40),
        ("feedback_*.npz", 16),
        ("trajectory_*.json", 8),
        ("repr_*.json", 52),
    ]:
        assert len(list(O.glob(f))) == n, (f, n)
    assert all(read(f)["drift"] == 0 for f in O.glob("trajectory_*.json"))
    for path, count in [
        ("branches", 40),
        ("outcomes", 40),
        ("feedback", 16),
        ("representation", 52),
    ]:
        d = pd.read_csv(O / (path + ".csv"))
        assert len(d) == count * (2 if path == "branches" else 1)
    assert (pd.read_csv(O / "feedback.csv").maxdiff < 1.0e-6).all()
    for f in O.glob("*_device.json"):
        assert read(f)["physical_gpu"] in [0, 1]
    for s in range(7540, 7544):
        d = read(O / f"{s}_A.json")
        assert d["steps"] == 768
        for k in ["000", "001", "010", "011", "100", "101", "110", "111", "H"]:
            assert len(read(O / f"{s}_{k}.json")["logs"]) == 256
    assert len([p for p in O.glob("7540_*_off.json")]) == 12
    print("Audit passed")


def backup(root):
    d = Path(root) / "runs/encoder_dynamics"
    rows = []
    for s in range(7540, 7544):
        for k in ["A", "101", "100"]:
            name = f"{s}_{k}"
            rows.append(
                (
                    ("" if k == "A" else "cache/") + name + ".pt",
                    read(O / (name + ".json"))["sha"],
                )
            )
    for line in (O / "models.tsv").read_text().splitlines():
        name, digest = line.split()
        rows.append(("models/" + name + ".pt", digest))
    assert len(rows) == 64
    for k, v in rows:
        assert hashlib.sha256((d / k).read_bytes()).hexdigest() == v, k
    (d / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in rows))
    print("Verified 64 checkpoints")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        backup(sys.argv[1])
    else:
        audit()
