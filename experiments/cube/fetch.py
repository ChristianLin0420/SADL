"""Resumable verified range transfer of the published SADL Cube data."""

import concurrent.futures as cf
import os
import subprocess
import time
import fcntl
from pathlib import Path
from experiments.pusht.design import digest

DEST = Path("runs/cube/cube_single_expert.h5").resolve()
SIZE = 101942558720
SHA = "0664d507c4ff12009010644c9ae950836f954e700c172ccf22e7423af1a55625"
URL = (
    "https://hf-mirror.com/DavidSunok/SADL/resolve/main/datasets/cube_single_expert.h5"
)


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    progress = DEST.with_suffix(".ranges")
    part = DEST.with_suffix(".part")
    step = 128 * 1024**2
    with progress.open("a+") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if DEST.exists():
            assert digest(DEST) == SHA
            return
        log.seek(0)
        done = set(map(int, log.readlines()))
        assert not done or part.exists()
        with part.open("r+b" if part.exists() else "w+b") as f:

            def one(a):
                b = min(a + step, SIZE)
                for trial in range(8):
                    p = subprocess.run(
                        [
                            "curl",
                            "-fsSL",
                            "--max-time",
                            "200",
                            "-r",
                            f"{a}-{b - 1}",
                            URL,
                        ],
                        stdout=subprocess.PIPE,
                    )
                    if not p.returncode and len(p.stdout) == b - a:
                        assert os.pwrite(f.fileno(), p.stdout, a) == b - a
                        os.fdatasync(f.fileno())
                        return a
                    time.sleep(min(30, 2**trial))
                raise RuntimeError(a)

            with cf.ThreadPoolExecutor(10) as pool:
                for t in cf.as_completed(
                    [pool.submit(one, a) for a in range(0, SIZE, step) if a not in done]
                ):
                    a = t.result()
                    print(a, file=log, flush=True)
                    done.add(a)
                    if len(done) % 20 == 0:
                        print(time.ctime(), len(done), flush=True)
        assert part.stat().st_size == SIZE and digest(part) == SHA
        part.rename(DEST)
        print("Verified", SHA)


if __name__ == "__main__":
    main()
