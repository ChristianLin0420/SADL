"""Disjoint CEM tasks with per-seed device affinity and admission checks."""

import os
import sys
import time
import fcntl
import subprocess
from unittest.mock import patch
from .design import OUT, KEYS, freeze, digest, read
from .device import owner
from . import planner
from experiments.pusht_replication import evaluate as base


def worker(device):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(device)
    assert set(read(OUT / "measurements.json")) == set(KEYS)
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


def stats(device):
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return tuple(map(int, raw.strip().split(",")))


def dispatch():
    jobs = []
    for slot in range(3):
        if slot:
            time.sleep(65)
        for device in [0, 1]:
            if all(
                (OUT / k / "planning.json").exists()
                for k in KEYS
                if owner(int(k[:4])) == device
            ):
                continue
            free, util = stats(device)
            print("admission check", slot, device, free, util, flush=True)
            if slot and (free < 30000 or (slot == 2 and util >= 85)):
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.pusht_confirm.dispatch",
                        str(device),
                    ],
                    env=env,
                )
            )
    codes = [j.wait() for j in jobs]
    if any(codes):
        raise RuntimeError(f"planner worker failure {codes}")
    freeze(OUT / "plans.json", {k: digest(OUT / k / "planning.json") for k in KEYS})


if __name__ == "__main__":
    worker(int(sys.argv[1]))
