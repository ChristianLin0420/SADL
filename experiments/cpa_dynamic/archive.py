"""Save scheduled checkpoints and independently evaluate the second render bank."""

from .pilot import *


def main(s):
    r = setup(s, "archive")
    bank = (*probes.prepare(r.b)[:4], dict(np.load(R / "new_sweeps.npz")))
    for step in [256, 768, 1280, 1792, 2304]:
        p = path(s, f"visit{step}")
        if not p.exists():
            src = path(s, {256: "warm", 2304: "fork"}.get(step, "prefix"))
            while not src.exists():
                time.sleep(3)
            while True:
                r.restore(src)
                if r.i < step:
                    time.sleep(5)
                else:
                    break
            if r.i > step:
                continue
            os.link(src, p)
        r.restore(p)
        assert r.i == step
        row = probes.measure(r, bank)
        atomic_json(T / f"{s}_shift{step}.json", dict(sha=sha(p), row=row))
        print(s, step, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
