"""Admit one additional disjoint planning job on each card with free memory."""

import sys
import fcntl
from unittest.mock import patch
from .dispatch import OUT, read, KEYS, owner, planner, base, stats


def main(device):
    assert set(read(OUT / "measurements.json")) == set(KEYS)
    free, util = stats(device)
    print("Additional admission", device, free, util)
    if free < 30000:
        return
    with patch.object(base, "OUT", OUT), patch.object(base, "cem", planner):
        for key in KEYS:
            if owner(int(key[:4])) != device:
                continue
            d = OUT / key
            with (d / "cem.lock").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not (d / "planning.json").exists():
                    print("start", key, "gpu", device, flush=True)
                    base.planning(key)
                    return


if __name__ == "__main__":
    main(int(sys.argv[1]))
