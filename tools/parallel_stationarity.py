"""Run disjoint frozen stationarity candidates concurrently on physical GPU 1."""
import argparse
import json
from pathlib import Path

import torch

from experiments.linear_dynamics.run_lockin_benchmark import cached_splits
from experiments.linear_dynamics.run_stationarity import analyze, data_identity
from experiments.linear_dynamics.runner import source_digest, write_json
from mh_peira_svreg.gpu_isolation import verify_gpu1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--root',type=Path,default=Path('runs/mh_rescue'))
    args=p.parse_args();torch.set_num_threads(1);verify_gpu1()
    root=args.root/'stationarity_cpu';root.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((args.root/'stationarity'/'frozen_protocol.json').read_text())
    frozen.update(execution_device='cpu',random_direction_backend='cpu',
                  note='All 40 candidates recomputed on CPU; partial GPU candidates excluded. Same seeds/budgets and deterministic windows; CPU RNG directions differ from GPU RNG draws.')
    datasets=[cached_splits(args.root,s) for s in frozen['seeds']]
    assert frozen['source_digest']==source_digest() and frozen['data_identity']==data_identity(datasets)
    contract_path=root/'frozen_protocol.json'
    assert json.loads(contract_path.read_text())==frozen
    index=0
    for seed,dataset in zip(frozen['seeds'],datasets):
        for k in frozen['dimensions']:
            for objective in frozen['objectives']:
                mine=index%args.workers==args.worker;index+=1
                path=root/f'seed{seed}_k{k}_{objective}.json'
                if not mine or path.exists(): continue
                result=analyze(dataset,seed,k,objective,device='cpu',iterations=frozen['iterations'])
                write_json(path,result)
                print(f'{seed} k={k} {objective}: grad={result["full"]["gradient_norm"]:.3g}',flush=True)
