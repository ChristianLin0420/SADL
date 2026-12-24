"""Circle recovery: 8 seeds, 8 frequencies, 6 methods; no frequency tuning."""
import argparse
import json
from pathlib import Path

import torch

from mh_peira_svreg.gpu_isolation import verify_gpu1
from .env import frequency_splits
from .runner import train_group, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("runs/mh_peira"))
    args = p.parse_args()
    root = args.output.resolve()
    verify_gpu1()
    torch.set_num_threads(1)
    frozen = json.loads((root / "frozen_config.json").read_text())
    seeds = list(range(8))
    frequencies = (.05, .1, .2, .35, .5, .65, .8, 1.)
    rows = []
    for omega in frequencies:
        datasets = [frequency_splits(s, omega) for s in seeds]
        for method in ("sg", "svreg", "slow_svreg", "slow_svreg_gate1", "peira", "mh_peira_svreg"):
            config = frozen["configurations"]["slow_svreg" if method == "slow_svreg_gate1" else method]
            result = train_group(datasets, seeds, method, 2, "standard", config, root / "frequency" / f"omega{omega}" / method)
            rows.extend([dict(r, omega=omega) for r in result])
            write_json(root / "frequency_results.json", rows)
            print(f"frequency {len(rows)}/384 omega={omega} {method}: R2={sum(r['signal_r2'] for r in result)/8:.4f}", flush=True)
    write_json(root / "FREQUENCY_COMPLETE.json", dict(runs=len(rows), frequencies=frequencies, seeds=seeds))


if __name__ == "__main__":
    main()
