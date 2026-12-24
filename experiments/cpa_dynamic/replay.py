"""Recover the overwritten 768 checkpoint by reproducing every recorded update."""

from .pilot import *
from .audit import support


def main(s):
    b, _, eligible = start(s, "replay")
    r = runner(s, b, eligible)
    r.restore(path(s, "warm"))
    bank = probes.prepare(b)
    r.branch("H")
    r.run(768)
    expected = torch.load(path(s, "fork"), map_location="cpu", weights_only=False)
    assert equal(r.logs, expected["logs"][:768])
    row = probes.measure(r, bank)
    assert equal(row, expected["curve"][1])
    r.curve.append(row)
    p = path(s, "visit768")
    r.save(p)
    alt = (*bank[:4], dict(np.load(R / "new_sweeps.npz")))
    atomic_json(
        T / f"{s}_shift768.json",
        dict(
            sha=sha(p),
            row=probes.measure(r, alt),
            replayed=512,
            logs_equal=True,
            probe_equal=True,
        ),
    )
    z, u = Targets(s).moments(r)
    np.savez_compressed(R / f"{s}_traj768.npz", z=z, u=u)
    d, _ = choose(z, u)
    atomic_json(T / f"{s}_traj768.json", d)
    atomic_json(T / f"{s}_proof768.json", support(z, u)[0])
    print("replay verified", s)


if __name__ == "__main__":
    main(int(sys.argv[1]))
