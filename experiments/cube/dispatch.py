"""Disjoint planning workers. One GPU per seed family throughout."""

import fcntl
import os
import subprocess
import sys
import time
from experiments.pusht.design import read, digest, freeze
from .data import ROOT, SEEDS, ARMS
from .train import owner

KEYS = [f"{s}_{a}" for s in SEEDS for a in ARMS]


def worker(device):
    assert int(os.environ["CUDA_VISIBLE_DEVICES"]) == device
    assert len(read(ROOT / "finals.json")) == 48
    for key in KEYS:
        if owner(int(key[:4])) != device:
            continue
        path = ROOT / key
        with (path / "planner.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (path / "cem.json").exists():
                continue
            print("starting", key, device, time.ctime(), flush=True)
            with (path / "planner.log").open("w") as log:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.cube.planning", key],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            r = read(path / "cem.json")
            print("complete", key, len(r["rows"]), r["seconds"], flush=True)


def dispatch():
    jobs = []
    for slot in range(3):
        if slot:
            time.sleep(85)
        for gpu in (0, 1):
            memory, util = map(
                int,
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--id=" + str(gpu),
                        "--query-gpu=memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                .strip()
                .split(","),
            )
            print("admission", gpu, memory, util, flush=True)
            if memory < 24000:
                continue
            if slot and any(job.poll() not in (0, None) for job in jobs):
                continue
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                MUJOCO_EGL_DEVICE_ID=str(gpu),
                MUJOCO_GL="egl",
            )
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-u", "-m", "experiments.cube.dispatch", str(gpu)],
                    env=env,
                )
            )
    codes = [j.wait() for j in jobs]
    assert not any(codes), codes
    freeze(ROOT / "plans.json", {k: digest(ROOT / k / "cem.json") for k in KEYS})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]))
    else:
        dispatch()
