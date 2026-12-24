"""Validation-selected post-collapse intervention; no test-based selection."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from mh_peira_svreg import MHPEIRALoss, SVRegLoss
from mh_peira_svreg.gpu_isolation import verify_gpu1
from .run_lockin_benchmark import cached_splits
from .runner import (EnsembleWorldModel, _clip_independently, bootstrap_interval,
                     dataset_digest, evaluate, source_digest, write_json)


METHODS = ('svreg', 'h1_svreg', 'mh_svreg')


def eligible_donor(initial_validation, final_validations):
    return (initial_validation['object_r2'] >= .7 and len(final_validations) == 2
            and all(r['object_r2'] < .7 and r['arm_r2'] >= .7 for r in final_validations))


def restore_donor(model, optimizer, sampling, projection, donor, lr):
    model.load_state_dict(copy.deepcopy(donor['model']))
    optimizer.load_state_dict(copy.deepcopy(donor['optimizer']))
    for group in optimizer.param_groups:
        group['lr'] = lr
    sampling.set_state(donor['sampling'].cpu())
    projection.set_state(donor['projection'].cpu())


def recovery_time(validation_curve):
    for prev, now in zip(validation_curve, validation_curve[1:]):
        if all(r['object_r2'] >= .7 and r['arm_r2'] >= .7 for r in (prev, now)):
            return now['step']
    return None


def parameter_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def donor_identity(donor):
    h = hashlib.sha256()
    def visit(value):
        if isinstance(value, torch.Tensor):
            array=value.detach().cpu().numpy()
            h.update(str((array.dtype,array.shape)).encode());h.update(array.tobytes())
        elif isinstance(value, dict):
            for key in sorted(value,key=str):
                h.update(repr(key).encode());visit(value[key])
        elif isinstance(value,(list,tuple)):
            h.update(str(len(value)).encode())
            for item in value: visit(item)
        else:
            h.update(repr(value).encode())
    visit({key:donor[key] for key in ('model','optimizer','sampling','projection','eligible')})
    return h.hexdigest()


def phase(datasets, seeds, k, method, config, output, donor=None, device='cuda:0'):
    """Atomic snapshots restore all state, including RNG and next-update position."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    contract = dict(source=source_digest(), seeds=seeds, k=k, method=method, config=config,
                    datasets=[dataset_digest(d) for d in datasets],
                    donor_hash=donor_identity(donor) if donor is not None else None)
    contract_path = output / 'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('changed rescue contract: use a new output directory')
    write_json(contract_path, contract)
    model = EnsembleWorldModel(datasets, seeds, k, 'biased').to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    sampling = torch.Generator(device=device).manual_seed(1200000 + seeds[0])
    projection = torch.Generator(device=device).manual_seed(1300000 + seeds[0])
    peira = MHPEIRALoss(k, horizons=(1,) if method == 'h1_svreg' else (1, 2, 4, 8),
                        replicas=len(seeds), total_steps=config['steps']).to(device)
    svreg = SVRegLoss(num_projections=64)
    if donor is not None:
        restore_donor(model, optimizer, sampling, projection, donor, config['lr'])
    start_hash = parameter_hash(model)
    curves, start = [[] for _ in seeds], 0
    path = output / 'last.pt'
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=False)
        if saved['contract'] != contract:
            raise ValueError('checkpoint contract mismatch')
        restore_donor(model, optimizer, sampling, projection, saved, config['lr'])
        peira.load_state_dict(saved['peira'])
        start, curves, start_hash = saved['step'], saved['curves'], saved['start_model_hash']
        if start == config['steps']:
            if 'test' not in saved:
                saved['test'] = evaluate(model, datasets, 'test')
                temporary = output / 'last.tmp'
                torch.save(saved, temporary); temporary.replace(path)
            return saved
    observations = torch.as_tensor(np.stack([d['train']['observations'] for d in datasets]), device=device)
    actions = torch.as_tensor(np.stack([d['train']['actions'] for d in datasets]), device=device)
    index = torch.arange(len(seeds), device=device)[:, None, None]
    offset = torch.arange(17, device=device)[None, None]
    torch.cuda.reset_peak_memory_stats() if str(device).startswith('cuda') else None
    before = time.perf_counter()

    def snapshot(step):
        validation = evaluate(model, datasets, 'validation')
        for curve, row in zip(curves, validation):
            curve.append(dict(step=step, **row))
        # Test probes are evaluated once at the end, after selection metadata exists.
        eligible = [eligible_donor(c[0], c[-2:]) for c in curves] if donor is None else donor['eligible']
        saved = copy.deepcopy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  sampling=sampling.get_state(), projection=projection.get_state(),
                                  peira=peira.state_dict(), step=step, curves=curves, contract=contract,
                                  eligible=eligible, start_model_hash=start_hash, final_model_hash=parameter_hash(model),
                                  seconds=time.perf_counter()-before,
                                  peak_memory_mib=torch.cuda.max_memory_allocated()/2**20 if str(device).startswith('cuda') else 0))
        temporary = output / 'last.tmp'; torch.save(saved, temporary); temporary.replace(path)
        return saved

    if start == 0 and all(not curve for curve in curves):
        snapshot(0)
    for step in range(start, config['steps']):
        episode = torch.randint(observations.shape[1], (len(seeds), config['batch_size'], 1), device=device, generator=sampling)
        times = torch.randint(observations.shape[2]-16, (len(seeds), config['batch_size'], 1), device=device, generator=sampling)+offset
        z = model.encode(observations[index, episode, times])
        action = actions[index, episode, times[..., :-1]]
        loss = (model.predict(z, action)-z[..., 1:, :]).square().mean((-3,-2,-1))
        # Both PEIRA arms have exactly the same prediction + SVReg terms.
        loss = loss + config['svreg_weight']*svreg(z, generator=projection)
        if method != 'svreg':
            loss = loss + config['alpha']*peira(z)['loss']
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f'nonfinite rescue loss at {step}')
        optimizer.zero_grad(set_to_none=True); loss.sum().backward()
        _clip_independently(model); optimizer.step()
        if (step+1)%config['log_every'] == 0 or step+1 == config['steps']:
            saved = snapshot(step+1)
    saved['test'] = evaluate(model, datasets, 'test')
    temporary = output / 'last.tmp'; torch.save(saved, temporary); temporary.replace(path)
    return saved


def summary(rows):
    groups, paired = [], []
    for k in sorted({r['k'] for r in rows}):
        for method in METHODS:
            group = [r for r in rows if r['k']==k and r['method']==method and r['eligible']]
            n = len(group)
            groups.append(dict(k=k, method=method, eligible=n,
                object_r2=bootstrap_interval([r['test']['object_r2'] for r in group]) if n else None,
                final_test_readable_with_arm=sum(r['test']['object_r2']>=.7 and r['test']['arm_r2']>=.7 for r in group),
                validation_recovered=sum(r['recovery_step'] is not None for r in group),
                restricted_time_mean=float(np.mean([r['recovery_step'] if r['recovery_step'] is not None else 2000 for r in group])) if n else None,
                arm_r2_mean=float(np.mean([r['test']['arm_r2'] for r in group])) if n else None,
                effective_rank_mean=float(np.mean([r['test']['effective_rank'] for r in group])) if n else None))
        mh = {r['seed']:r for r in rows if r['k']==k and r['method']=='mh_svreg' and r['eligible']}
        for baseline in ('svreg','h1_svreg'):
            other = {r['seed']:r for r in rows if r['k']==k and r['method']==baseline and r['eligible']}
            seeds = sorted(mh.keys() & other.keys())
            paired.append(dict(k=k, contrast=f'mh_svreg minus {baseline}', seeds=seeds,
                object_r2_delta=bootstrap_interval([mh[s]['test']['object_r2']-other[s]['test']['object_r2'] for s in seeds]) if seeds else None,
                sufficient_seeds=len(seeds)>=5))
    return dict(groups=groups, paired=paired, note='Unadjusted paired bootstrap intervals; primary analysis uses validation-qualified donors only.')


def run(root, seeds, dimensions=(4,6), steps=2000, device='cuda:0'):
    torch.set_num_threads(1); root.mkdir(parents=True, exist_ok=True)
    write_json(root/'gpu_receipt.json', verify_gpu1())
    frozen = dict(seeds=seeds, dimensions=list(dimensions), steps=steps, donor_lr=.01,
                  intervention_lr=.003, alpha=.1, svreg_weight=1., batch_size=64, log_every=100,
                  source_digest=source_digest(), criterion='initial validation readable, object<.7 and arm>=.7 at final two donor logs')
    path=root/'frozen_protocol.json'
    if path.exists() and json.loads(path.read_text())!=frozen:
        raise ValueError('frozen rescue protocol changed')
    write_json(path, frozen)
    datasets=[cached_splits(root,s) for s in seeds]
    rows, donors=[], []
    config=dict(steps=steps, lr=.01, alpha=.1, svreg_weight=1., batch_size=64, log_every=100)
    for k in dimensions:
        donor=phase(datasets,seeds,k,'svreg',config,root/f'k{k}'/'donor',device=device)
        for i,s in enumerate(seeds):
            donors.append(dict(seed=s,k=k,eligible=donor['eligible'][i], initial_validation=donor['curves'][i][0],
                               final_validations=donor['curves'][i][-2:], test=donor['test'][i]))
        write_json(root/'donors.json',donors)
        print(f'k={k}: eligible {sum(donor["eligible"])}/{len(seeds)}',flush=True)
        for method in METHODS:
            result=phase(datasets,seeds,k,method,dict(config,lr=.003),root/f'k{k}'/method,donor,device)
            if result['start_model_hash']!=donor['final_model_hash']:
                raise AssertionError('intervention did not start from donor')
            for i,s in enumerate(seeds):
                rows.append(dict(seed=s,k=k,method=method,eligible=donor['eligible'][i],test=result['test'][i],
                    initial_validation=result['curves'][i][0],recovery_step=recovery_time(result['curves'][i]),
                    start_model_hash=result['start_model_hash'],seconds=result['seconds'],peak_memory_mib=result['peak_memory_mib']))
            write_json(root/'rescue_results.json',rows); write_json(root/'rescue_statistics.json',summary(rows))
            write_json(root/f'k{k}'/method/'validation_curves.json',result['curves'])
            print(f'k={k} {method} complete',flush=True)
    write_json(root/'RESCUE_COMPLETE.json',dict(donors=len(donors),interventions=len(rows),eligible=sum(d['eligible'] for d in donors)))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('runs/mh_rescue'))
    args=p.parse_args(); run(args.output.resolve(),list(range(20,40)))
