"""Device-only amendment. Resume missing work with GPU 0 and EGL 0 exclusively."""

import os, sys, fcntl, subprocess, time
from .dispatch import KEYS, ROOT, digest, freeze, read


def path(k, m):
    return ROOT / "plans" / k / (m + ".json")


def worker():
    done = read(ROOT / "switch.json")["completed"]
    for k, m in sorted(KEYS, key=lambda e: int(e[0][:4]) % 2, reverse=True):
        p = path(k, m)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if p.exists():
                continue
            assert k + "_" + m not in done
            print("starting", k, m, time.ctime(), flush=True)
            with p.with_suffix(".gpu0.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.correspondence.single",
                        k,
                        m,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print("complete", k, m, read(p)["seconds"], flush=True)


def manifest():
    return {k + "_" + m: digest(path(k, m)) for k, m in KEYS if path(k, m).exists()}


if __name__ == "__main__":
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"
    )
    if sys.argv[1] == "freeze":
        freeze(
            ROOT / "switch.json",
            dict(completed=manifest(), device=0, code=digest(__file__)),
        )
    elif sys.argv[1] == "worker":
        worker()
    elif sys.argv[1] == "collect":
        d = manifest()
        assert len(d) == len(KEYS)
        freeze(ROOT / "plans.json", d)
    else:
        from . import planning

        assert digest(__file__) == read(ROOT / "switch.json")["code"]
        planning.owner = lambda seed: 0
        planning.run(*sys.argv[1:])
