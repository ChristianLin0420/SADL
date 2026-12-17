"""Prepare a disjoint donor bank with the archived selection predicate."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing
import json
import sys
import torch

from experiments.linear_dynamics.run_final_gate import (
    bank_entries,
    freeze_bank,
    cohorts,
    _cache_task,
    cached_splits,
    phase,
    write_json,
)
from experiments.pusht_confirm.device import verify


def receipt():
    r = verify(0)
    r.pop("process_listing")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    return dict(
        **r,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(0),
        python=sys.version
    )


def main(root):
    write_json(root / "device.json", receipt())
    train = dict(
        steps=2000, lr=0.01, alpha=0.1, svreg_weight=1.0, batch_size=64, log_every=100
    )
    cfg = dict(candidate_seeds=list(range(6000, 6200)), cohort_size=50, **train)
    path = root / "frozen_protocol.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("different donor contract")
    write_json(path, cfg)
    with ProcessPoolExecutor(
        3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = {
            s: pool.submit(_cache_task, (str(root), s)) for s in cfg["candidate_seeds"]
        }
        entries = []
        for seeds in cohorts(cfg):
            for s in seeds:
                tasks[s].result()
            group = "cohort" + str(seeds[0])
            print("training", group, flush=True)
            d = phase(
                [cached_splits(root, s) for s in seeds],
                seeds,
                4,
                "svreg",
                train,
                root / "donors" / group,
            )
            entries.extend(bank_entries(d, group))
            print(group, d["seconds"], sum(d["eligible"]), flush=True)
    bank = freeze_bank(root, entries, cfg["candidate_seeds"], cfg)
    print("eligible", len(bank["eligible_seeds"]), bank["bank_sha256"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
