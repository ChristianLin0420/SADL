"""Fixed candidate pool, immutable validation-only bank, matched rescue arms."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

from mh_peira_svreg.gpu_isolation import verify_gpu1
from .run_lockin_benchmark import cached_splits
from .run_rescue import METHODS, donor_identity, eligible_donor, phase, recovery_time
from .runner import clean, dataset_digest, source_digest, write_json


def canonical_hash(value):
    return hashlib.sha256(json.dumps(clean(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def frozen_configuration():
    return dict(candidate_seeds=list(range(40,440)),latent_dim=4,cohort_size=20,
        minimum_eligible=20,steps=2000,batch_size=64,log_every=100,donor_lr=.01,
        intervention_lr=.003,svreg_weight=1.,alpha=.1,ridge=.1,
        methods=list(METHODS),mh_horizons=[1,2,4,8],h1_horizons=[1],
        source_digest=source_digest(),bootstrap_resamples=10000,bootstrap_seed=24680,
        mh_family_endpoints=3,mh_object_margin=.01,mh_time_margin=100,arm_margin=.01,
        rescue_object_margin=.05,rescue_readability_minimum=.8,
        selection='initial validation object>=.7; last two validation object<.7 and arm>=.7',
        split_policy='train-only contact calibration; validation-only bank; test endpoints never select donors')


def ensure_protocol(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    config=frozen_configuration();path=root/'frozen_protocol.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('frozen protocol changed; use a new output directory')
    write_json(path,config)
    return config


def validate_curve(curve):
    if [r.get('step') for r in curve]!=list(range(0,2001,100)):
        raise ValueError('validation curve must contain the complete ordered logging grid')
    for r in curve:
        for key in ('object_r2','arm_r2'):
            if r.get(key) is None or not np.isfinite(r[key]):
                raise ValueError('validation scores must be finite')


def bank_entries(donor,cohort):
    seeds=donor['contract']['seeds']
    if donor['step']!=2000 or len(seeds)!=len(donor['curves']):
        raise ValueError('donor is incomplete')
    identity=donor_identity(donor)
    rows=[]
    for i,(seed,curve) in enumerate(zip(seeds,donor['curves'])):
        validate_curve(curve)
        if [r['step'] for r in curve[-2:]]!=[1900,2000]:
            raise ValueError('donor validation endpoints missing')
        rows.append(dict(seed=seed,cohort=cohort,replica_index=i,
            eligible=eligible_donor(curve[0],curve[-2:]),initial_validation=curve[0],
            final_validations=curve[-2:],parent_donor_identity=identity,
            donor_contract_sha256=canonical_hash(donor['contract'])))
    return clean(rows)


def freeze_bank(root,entries,expected_seeds,protocol):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    seeds=[r['seed'] for r in entries]
    if sorted(seeds)!=sorted(expected_seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('incomplete or duplicate candidate pool')
    bank=dict(protocol_sha256=canonical_hash(protocol),expected_seeds=expected_seeds,
              entries=sorted(entries,key=lambda r:r['seed']),eligible_seeds=sorted(r['seed'] for r in entries if r['eligible']))
    bank['bank_sha256']=canonical_hash(bank)
    path=root/'BANK_FROZEN.json'
    if path.exists():
        if json.loads(path.read_text())!=bank:
            raise ValueError('frozen bank changed')
    elif (root/'interventions').exists():
        raise ValueError('cannot create frozen bank after interventions started')
    else:
        write_json(path,bank)
    return bank


def verify_bank(root,entry_groups):
    path=Path(root)/'BANK_FROZEN.json'
    if not path.exists():
        raise ValueError('a frozen bank is required before interventions')
    bank=json.loads(path.read_text());claimed=bank.pop('bank_sha256')
    if canonical_hash(bank)!=claimed:
        raise ValueError('frozen bank integrity failure')
    entries=sorted([r for group in entry_groups for r in group],key=lambda r:r['seed'])
    if entries!=bank['entries']:
        raise ValueError('donor or validation state changed after bank freeze')
    bank['bank_sha256']=claimed
    return bank


def state_model_hash(state):
    h=hashlib.sha256()
    for name,value in state.items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def select_replicas(donor,indices):
    size=len(donor['eligible'])
    if not indices or len(set(indices))!=len(indices) or min(indices)<0 or max(indices)>=size:
        raise ValueError('need distinct valid selected replicas')
    result=copy.deepcopy(donor)
    for name,tensor in donor['model'].items():
        if tensor.ndim==0 or tensor.shape[0]!=size:
            raise ValueError('unexpected non-replica model state')
        result['model'][name]=tensor[indices].clone()
    for state in result['optimizer']['state'].values():
        for name,tensor in state.items():
            if isinstance(tensor,torch.Tensor) and tensor.ndim:
                if tensor.shape[0]!=size:
                    raise ValueError('unexpected non-replica Adam state')
                state[name]=tensor[indices].clone()
    for key in ('eligible','curves','test'):
        if key in result:
            result[key]=[copy.deepcopy(donor[key][i]) for i in indices]
    result['contract']=dict(donor['contract'],seeds=[donor['contract']['seeds'][i] for i in indices],
        datasets=[donor['contract']['datasets'][i] for i in indices],selected_indices=indices,
        parent_donor_identity=donor_identity(donor))
    result['final_model_hash']=state_model_hash(result['model'])
    return result


def verify_selected_data(donor,datasets):
    if [dataset_digest(d) for d in datasets]!=donor['contract']['datasets']:
        raise ValueError('selected donor data changed after training')


def interval(values,coverage=.95):
    values=np.asarray(values,dtype=float)
    if not len(values):return None
    if not np.isfinite(values).all():raise ValueError('nonfinite outcome')
    rng=np.random.default_rng(24680)
    means=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
    tail=(1-coverage)/2
    return dict(n=len(values),mean=float(values.mean()),coverage=coverage,
                interval=np.quantile(means,[tail,1-tail]).tolist())


def final_statistics(rows,eligible_seeds):
    seeds=sorted(eligible_seeds)
    expected={(s,m) for s in seeds for m in METHODS}
    observed=[(r['seed'],r['method']) for r in rows]
    if len(observed)!=len(expected) or set(observed)!=expected:
        raise ValueError('complete unique treatment pairs required')
    for row in rows:
        validate_curve(row['validation_curve'])
        if row['recovery_step']!=recovery_time(row['validation_curve']):
            raise ValueError('exported recovery time differs from validation curve')
    by={(r['seed'],r['method']):r for r in rows}
    groups=[]
    for method in METHODS:
        selected=[by[s,method] for s in seeds]
        group=dict(method=method,n=len(selected),
            final_test_readable_with_arm=sum(r['test']['object_r2']>=.7 and r['test']['arm_r2']>=.7 for r in selected),
            validation_recovered=sum(r['recovery_step'] is not None for r in selected))
        for metric in ('object_r2','arm_r2','effective_rank','jaggedness','arm_distance_rho'):
            group[metric]=interval([r['test'][metric] for r in selected])
        group['restricted_recovery_time']=interval([r['recovery_step'] if r['recovery_step'] is not None else 2000 for r in selected])
        groups.append(group)
    def delta(treatment,baseline,metric,coverage=.95):
        if metric=='time_advantage':
            time=lambda r:r['recovery_step'] if r['recovery_step'] is not None else 2000
            values=[time(by[s,baseline])-time(by[s,treatment]) for s in seeds]
        else:
            values=[by[s,treatment]['test'][metric]-by[s,baseline]['test'][metric] for s in seeds]
        return interval(values,coverage)
    adjusted=1-.05/3
    primary={metric:delta('mh_svreg','h1_svreg',metric,adjusted) for metric in ('object_r2','time_advantage','arm_r2')}
    h1={metric:delta('h1_svreg','svreg',metric) for metric in ('object_r2','arm_r2')}
    mh_svreg={metric:delta('mh_svreg','svreg',metric) for metric in ('object_r2','arm_r2','time_advantage')}
    adequate=len(seeds)>=20
    lower=lambda x:x['interval'][0]
    meaningful=bool(adequate and (lower(primary['object_r2'])>.01 or lower(primary['time_advantage'])>100)
                    and lower(primary['object_r2'])>-.01 and lower(primary['arm_r2'])>-.01)
    h1_group=next(g for g in groups if g['method']=='h1_svreg')
    rescue=bool(adequate and lower(h1['object_r2'])>.05 and lower(h1['arm_r2'])>-.01
                and h1_group['final_test_readable_with_arm']/len(seeds)>=.8)
    return clean(dict(n=len(seeds),adequate_bank=adequate,eligible_seeds=seeds,groups=groups,
        primary_mh_minus_h1=primary,h1_minus_svreg=h1,mh_minus_svreg=mh_svreg,
        meaningful_mh_benefit=meaningful,peira_rescue_supported=rescue,
        visual_training_authorized=False,
        inference='Paired donor-seed bootstrap; primary three-endpoint family uses Bonferroni-adjusted intervals. Selection is conditional on validation collapse.'))


def _cache_task(args):
    root,seed=args
    cached_splits(Path(root),seed)
    return seed


def cohorts(config):
    seeds=config['candidate_seeds'];size=config['cohort_size']
    return [seeds[i:i+size] for i in range(0,len(seeds),size)]


def run_donors(root):
    config=ensure_protocol(root);torch.set_num_threads(1)
    write_json(root/'gpu_receipt.json',verify_gpu1())
    missing=[s for s in config['candidate_seeds'] if not (root/'data'/f'seed{s}.pkl').exists()]
    if missing:
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(_cache_task,(str(root),s)) for s in missing]
            for index,future in enumerate(as_completed(futures),1):
                future.result()
                if index%20==0 or index==len(missing):print(f'datasets {index}/{len(missing)} prepared',flush=True)
    phase_config=dict(steps=2000,lr=.01,alpha=.1,svreg_weight=1.,batch_size=64,log_every=100)
    entries=[]
    for seeds in cohorts(config):
        name=f'cohort{seeds[0]}'
        datasets=[cached_splits(root,s) for s in seeds]
        donor=phase(datasets,seeds,4,'svreg',phase_config,root/'donors'/name)
        entries.extend(bank_entries(donor,name))
        write_json(root/'donor_progress.json',dict(completed=len(entries),eligible=sum(r['eligible'] for r in entries)))
        print(f'donors {len(entries)}/400, eligible {sum(r["eligible"] for r in entries)}',flush=True)
    bank=freeze_bank(root,entries,config['candidate_seeds'],config)
    write_json(root/'DONORS_COMPLETE.json',dict(candidates=400,eligible=len(bank['eligible_seeds']),bank_sha256=bank['bank_sha256']))
    print(f'BANK FROZEN: {len(bank["eligible_seeds"])} eligible donors',flush=True)
    return bank


def run_rescue(root):
    config=ensure_protocol(root);torch.set_num_threads(1)
    write_json(root/'rescue_gpu_receipt.json',verify_gpu1())
    load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
    entry_groups=[]
    for seeds in cohorts(config):
        name=f'cohort{seeds[0]}';entry_groups.append(bank_entries(load(root/'donors'/name/'last.pt'),name))
    bank=verify_bank(root,entry_groups)
    if bank['protocol_sha256']!=canonical_hash(config):raise ValueError('bank protocol differs')
    selected=set(bank['eligible_seeds']);rows=[]
    phase_config=dict(steps=2000,lr=.003,alpha=.1,svreg_weight=1.,batch_size=64,log_every=100)
    for seeds in cohorts(config):
        indices=[i for i,s in enumerate(seeds) if s in selected]
        if not indices:continue
        name=f'cohort{seeds[0]}';donor=load(root/'donors'/name/'last.pt')
        sliced=select_replicas(donor,indices)
        # Derive eligibility from the bank, never from any held-out test endpoint.
        sliced['eligible']=[True]*len(indices)
        chosen=[seeds[i] for i in indices];datasets=[cached_splits(root,s) for s in chosen]
        verify_selected_data(sliced,datasets)
        for method in METHODS:
            result=phase(datasets,chosen,4,method,phase_config,root/'interventions'/name/method,donor=sliced)
            if result['start_model_hash']!=sliced['final_model_hash']:raise AssertionError('unmatched start parameters')
            for i,s in enumerate(chosen):
                validate_curve(result['curves'][i])
                rows.append(clean(dict(seed=s,method=method,cohort=name,test=result['test'][i],
                    donor_test=donor['test'][indices[i]],validation_curve=result['curves'][i],
                    recovery_step=recovery_time(result['curves'][i]),
                    start_model_hash=result['start_model_hash'],parent_donor_identity=donor_identity(donor),
                    selected_donor_identity=donor_identity(sliced),bank_sha256=bank['bank_sha256'],
                    seconds=result['seconds'],peak_memory_mib=result['peak_memory_mib'])))
            write_json(root/'rescue_results.json',rows)
            print(f'interventions {len(rows)}/{len(selected)*3}: {name} {method}',flush=True)
    stats=final_statistics(rows,bank['eligible_seeds'])
    write_json(root/'final_statistics.json',stats)
    write_json(root/'FINAL_GATE_COMPLETE.json',dict(candidates=400,eligible=len(selected),interventions=len(rows),
        meaningful_mh_benefit=stats['meaningful_mh_benefit'],peira_rescue_supported=stats['peira_rescue_supported'],
        bank_sha256=bank['bank_sha256']))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path('runs/mh_final_gate'))
    parser.add_argument('--stage',choices=('donors','rescue','all'),default='all')
    args=parser.parse_args();root=args.output.resolve()
    if args.stage in ('donors','all'):run_donors(root)
    if args.stage in ('rescue','all'):run_rescue(root)
