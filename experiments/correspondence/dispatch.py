"""Disjoint planning workers. One GPU per seed family throughout."""

import fcntl
import os
import subprocess
import sys
import time
from experiments.pusht.design import read, digest, freeze
from .match import ROOT, SEEDS, OLD
from pathlib import Path
from experiments.cube.train import owner

KEYS = [
    (f"{s}_{a}", kind)
    for s in SEEDS
    for kind in ("pure", "guide", "retrieve")
    for a in ("LC" if kind == "pure" else "ALCES")
]


def design():
    files = [
        ROOT / "finals.json",
        OLD / "finals.json",
        OLD / "plans.json",
        OLD / "split.json",
        OLD / "data.json",
        ROOT / "design.json",
    ]
    files.extend(
        Path("experiments/correspondence") / (n + ".py")
        for n in ["prior", "planning", "dispatch"]
    )
    for k in ("guide", "retrieve", "pure"):
        f = ROOT / "plans" / "4299_A" / (k + ".json")
        d = read(f)
        assert len(d["rows"]) == 2 and d["kind"] == k
        files.append(f)
    freeze(ROOT / "planner_design.json", {str(p): digest(p) for p in files})


def worker(device):
    assert int(os.environ["CUDA_VISIBLE_DEVICES"]) == device
    assert len(read(ROOT / "finals.json")) == 24
    for key, kind in KEYS:
        if owner(int(key[:4])) != device:
            continue
        path = ROOT / "plans" / key
        path.mkdir(exist_ok=True, parents=True)
        with (path / (kind + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (path / (kind + ".json")).exists():
                continue
            print("starting", key, kind, device, time.ctime(), flush=True)
            with (path / (kind + ".log")).open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.correspondence.planning",
                        key,
                        kind,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            r = read(path / (kind + ".json"))
            print("complete", key, kind, len(r["rows"]), r["seconds"], flush=True)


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
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.correspondence.dispatch",
                        str(gpu),
                    ],
                    env=env,
                )
            )
    codes = [j.wait() for j in jobs]
    assert not any(codes), codes
    freeze(
        ROOT / "plans.json",
        {
            k + "_" + mode: digest(ROOT / "plans" / k / (mode + ".json"))
            for k, mode in KEYS
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        design()
    elif sys.argv[1:]:
        worker(int(sys.argv[1]))
    else:
        dispatch()
