"""Audit the fixed-bank gate and build compact, source-grounded review artifacts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.linear_dynamics.run_final_gate import (canonical_hash, cohorts,
    final_statistics, frozen_configuration, bank_entries, verify_bank,
    select_replicas, verify_selected_data, validate_curve)
from experiments.linear_dynamics.run_rescue import donor_identity, recovery_time
from experiments.linear_dynamics.run_lockin_benchmark import cached_splits
from experiments.linear_dynamics.runner import write_json


def validate_exported_row(row,state,parent,replica,parent_replica,method,seeds):
    if state['contract']['method']!=method or state['contract']['seeds']!=seeds:
        raise ValueError('checkpoint method or selected seed order differs')
    curve=state['curves'][replica];validate_curve(curve)
    if (row['seed']!=seeds[replica] or row['method']!=method
            or row['test']!=state['test'][replica] or row['validation_curve']!=curve
            or row['donor_test']!=parent['test'][parent_replica]
            or row['recovery_step']!=recovery_time(curve)):
        raise ValueError('exported endpoint, donor baseline or recovery time differs from checkpoint')


def audit(root):
    root=Path(root);read=lambda p:json.loads(p.read_text())
    load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
    config=read(root/'frozen_protocol.json')
    if config!=frozen_configuration():raise ValueError('changed frozen protocol')
    entries=[]
    for seeds in cohorts(config):
        name=f'cohort{seeds[0]}';d=load(root/'donors'/name/'last.pt')
        if d['contract']['source']!=config['source_digest']:raise ValueError('changed donor source')
        entries.append(bank_entries(d,name))
    bank=verify_bank(root,entries)
    if bank['protocol_sha256']!=canonical_hash(config):raise ValueError('changed bank protocol')
    if bank['expected_seeds']!=config['candidate_seeds']:raise ValueError('changed candidate pool')
    rows=read(root/'rescue_results.json') if (root/'rescue_results.json').exists() else []
    stats=final_statistics(rows,bank['eligible_seeds'])
    if stats!=read(root/'final_statistics.json'):raise ValueError('statistics differ from recomputation')
    rows_by={(r['seed'],r['method']):r for r in rows}
    max_difference=0.;verified=0
    for seeds in cohorts(config):
        indices=[i for i,s in enumerate(seeds) if s in bank['eligible_seeds']]
        if not indices:continue
        name=f'cohort{seeds[0]}';parent=load(root/'donors'/name/'last.pt')
        donor=select_replicas(parent,indices);donor['eligible']=[True]*len(indices)
        datasets=[cached_splits(root,seeds[i]) for i in indices];verify_selected_data(donor,datasets)
        arms=[]
        for method in ('svreg','h1_svreg','mh_svreg'):
            path=root/'interventions'/name/method
            state=load(path/'last.pt');arms.append(state)
            if path.joinpath('contract.json').stat().st_mtime_ns < (root/'BANK_FROZEN.json').stat().st_mtime_ns:
                raise ValueError('intervention precedes frozen bank')
            assert state['contract']['donor_hash']==donor_identity(donor)
            assert state['start_model_hash']==donor['final_model_hash'] and state['step']==2000
            assert state['contract']['source']==config['source_digest']
            assert all(float(x['step'])==4000 for x in state['optimizer']['state'].values())
            for j,index in enumerate(indices):
                seed=seeds[index];row=rows_by[seed,method]
                validate_exported_row(row,state,parent,j,index,method,[seeds[i] for i in indices])
                assert row['bank_sha256']==bank['bank_sha256']
                assert row['parent_donor_identity']==donor_identity(parent)
                assert row['selected_donor_identity']==donor_identity(donor)
                for metric in ('object_r2','arm_r2'):
                    difference=abs(state['curves'][j][0][metric]-parent['curves'][index][-1][metric])
                    max_difference=max(max_difference,difference)
                verified+=1
        for key in ('sampling','projection'):
            assert all(torch.equal(arms[0][key],a[key]) for a in arms[1:])
        assert arms[1]['peira']['sigma'].shape[:2]==(1,len(indices))
        assert arms[2]['peira']['sigma'].shape[:2]==(4,len(indices))
    assert max_difference<1e-4
    return bank,rows,stats,dict(candidates=len(bank['entries']),eligible=len(bank['eligible_seeds']),
        audited_interventions=verified,all_starts_and_adam_steps_matched=True,all_final_streams_matched=True,
        initial_validation_max_abs_difference=max_difference,bank_sha256=bank['bank_sha256'],
        statistics_recomputed=True,source_digest=config['source_digest'])


def render(root,output):
    bank,rows,stats,receipt=audit(root);output.mkdir(parents=True,exist_ok=True)
    write_json(output/'audit.json',receipt)
    for name in ('frozen_protocol.json','BANK_FROZEN.json','final_statistics.json','FINAL_GATE_COMPLETE.json','gpu_receipt.json','rescue_gpu_receipt.json'):
        (output/name).write_bytes((root/name).read_bytes())
    # Keep compact curves for every selected seed; full spectral logs/checkpoints stay remote.
    compact=[dict(seed=r['seed'],method=r['method'],donor_test=r['donor_test'],test=r['test'],
                  recovery_step=r['recovery_step'],validation_curve=[{key:v[key] for key in ('step','object_r2','arm_r2','effective_rank','jaggedness','arm_distance_rho')} for v in r['validation_curve']]) for r in rows]
    write_json(output/'per_seed.json',compact)
    fields=['seed','method','donor_test_object_r2','object_r2','arm_r2','effective_rank','jaggedness','arm_distance_rho','recovery_step']
    with (output/'per_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            writer.writerow(dict(seed=r['seed'],method=r['method'],donor_test_object_r2=r['donor_test']['object_r2'],
                recovery_step=r['recovery_step'],**{key:r['test'][key] for key in fields[3:-1]}))
    n=stats['n'];example={r['seed']:r['donor_test'] for r in rows}
    baseline_failed=sum(x['object_r2']<.7 and x['arm_r2']>=.7 for x in example.values())
    already_readable=sum(x['object_r2']>=.7 and x['arm_r2']>=.7 for x in example.values())
    phases={(r['cohort'],r['method']):r for r in rows}
    accounting=dict(candidate_attempts=400,selected_donors=n,matched_continuations=len(rows),
        backend='physical GPU 1, NVIDIA L20Y; vectorized independent replicas',
        summed_cohort_phase_seconds={m:sum(r['seconds'] for (c,method),r in phases.items() if method==m) for m in ('svreg','h1_svreg','mh_svreg')},
        maximum_pytorch_allocated_mib=max((r['peak_memory_mib'] for r in rows),default=0),
        caveat='Cohort phase times include validation/checkpoint logging; do not sum duplicate per-seed phase times or interpret these as isolated per-seed latency.')
    if (root/'STATUS.txt').exists():
        accounting['initial_pipeline_wall_minutes']=(root.joinpath('STATUS.txt').stat().st_mtime-root.joinpath('gpu_receipt.json').stat().st_mtime)/60
    write_json(output/'compute_accounting.json',accounting)
    fmt=lambda x:'NA' if x is None else f"{x['mean']:.4g} [{x['interval'][0]:.4g}, {x['interval'][1]:.4g}]"
    lines=['# Final synthetic rescue gate','',
        f"Fixed candidate pool: **400** fresh k=4 donors (seeds 40–439). Validation-selected bank: **{n}** donors; **{len(rows)}** matched continuations. "
        f'Eligible donors also below the object threshold with arm retained on test at intervention: {baseline_failed}/{n}.','',
        'All 400 donor attempts finished before the bank was frozen and any rescue began. Test scores did not select checkpoints. '
        'Candidate pool and hyperparameters were not expanded or tuned after outcomes. Each arm uses the same sliced donor parameters, Adam moments, '
        'optimizer step and sampling/projection streams. H1 and MH differ only in horizons.','',
        '## Primary endpoint results','',
        '| Method | n | Final object R² [95% CI] | Test readable + arm retained | Validation recovery | Restricted confirmation time [95% CI], updates |',
        '|---|---:|---|---:|---:|---|']
    for g in stats['groups']:
        lines.append(f"| {g['method']} | {g['n']} | {fmt(g['object_r2'])} | {g['final_test_readable_with_arm']}/{n} | {g['validation_recovered']}/{n} | {fmt(g['restricted_recovery_time'])} |")
    lines+=['','Validation recovery requires two consecutive logs with arm and object R²>=.7; time is the confirming log. '
        'Nonrecoveries are censored at 2,000 updates. Final test readability is a separate outcome.','',
        '## MH minus H1: predeclared primary family','',
        '| Endpoint | Mean difference [98.3333% Bonferroni-adjusted interval] |',
        '|---|---|']
    for metric,x in stats['primary_mh_minus_h1'].items():lines.append(f'| {metric} | {fmt(x)} |')
    lines+=['','Positive time advantage means MH recovers faster. Meaningful MH benefit requires object lower bound >+.01 or '
        'time lower bound >100 updates, plus object and arm lower bounds >-.01, n>=20, and complete treatment pairs.','',
        '## H1 minus SVReg: rescue replication','']
    for metric,x in stats['h1_minus_svreg'].items():lines.append(f'- {metric}: {fmt(x)} (95% paired interval).')
    lines+=['','## Geometry (descriptive)','',
        '| Method | Arm R² [95% CI] | Effective rank [95% CI] | Jaggedness [95% CI] | Arm distance correlation [95% CI] |',
        '|---|---|---|---|---|']
    for g in stats['groups']:
        lines.append(f"| {g['method']} | {fmt(g['arm_r2'])} | {fmt(g['effective_rank'])} | {fmt(g['jaggedness'])} | {fmt(g['arm_distance_rho'])} |")
    lines+=['','Geometry uses stochastic held-out trajectories, not the visual paper’s scripted-route score.','',
        '## Frozen gate decisions','',f"- Adequate donor bank (n>=20): **{stats['adequate_bank']}**.",
        f"- PEIRA rescue replication supported: **{stats['peira_rescue_supported']}**.",
        f"- Meaningful MH benefit over H1: **{stats['meaningful_mh_benefit']}**.",
        '- Visual training: **on hold pending review**.','',
        '## Interpretation for review','',
        ('The frozen PEIRA rescue replication gate passes.' if stats['peira_rescue_supported'] else 'The frozen PEIRA rescue replication gate does not pass.'),
        ('The multi-horizon practical-benefit gate passes.' if stats['meaningful_mh_benefit'] else 'The multi-horizon practical-benefit gate does not pass. This study supplies no reason to prefer MH over H1 under this protocol.'),'',
        f'All {n} donors were selected using validation collapse. Of these, {already_readable} were already readable with arm retention on test before intervention; '
        f'{baseline_failed} had lost test object readout while retaining arm readout. Final test readability must not be called {n} independent test-collapse rescues. '
        'The primary analysis retains every validation-selected donor; test-baseline transitions are descriptive.','',
        'Recovery time has 100-update logging resolution. Equal confirmation times do not establish identical sub-100-update dynamics. '
        'Continued SVReg can recover some checkpoints, so the observed failure is not uniformly irreversible. '
        'Higher effective rank and lower arm-only distance correlation describe a representation change; they do not establish uniformly better geometry.','',
        'If reviewing the next visual milestone, H1+SVReg is the simpler empirical candidate when the rescue gate passes and the MH gate does not. '
        'Any visual pilot still requires the user’s review; neither a full visual study nor a multi-horizon mechanism claim is authorized by these data alone.','',
        'Failure to meet superiority does not establish general equivalence. Intervals are conditional on validation-selected donors '
        'from this generator and fixed protocol. The minimum sample is an adequacy threshold, not a formal power guarantee. '
        'Bootstrap uses 10,000 paired donor-seed resamples; its nominal coverage is approximate. '
        'Finite sample sizes, shared evaluation protocol and fixed capacity limit generalization. '
        'This gate supplies no new stationary-point or strict-saddle evidence; earlier combined-objective nonconvergence remains unresolved.','',
        '## Reproduction','',
        'Run on the isolated remote research server with the recorded Python 3.10 environment:','',
        '```bash','cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl',
        'export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD"',
        '/root/envs/mh_peira_svreg/bin/python -m experiments.linear_dynamics.run_final_gate --stage donors',
        '/root/envs/mh_peira_svreg/bin/python -m experiments.linear_dynamics.run_final_gate --stage rescue',
        '/root/envs/mh_peira_svreg/bin/python tools/report_final_gate.py','```','']
    (output/'RESULTS.md').write_text('\n'.join(lines))
    if not n:return
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for method,color,offset in [('svreg','#787E85',0),('h1_svreg','#20242A',-.07),('mh_svreg','#3A6183',.02)]:
        selected=sorted([r for r in rows if r['method']==method],key=lambda r:r['seed'])
        x=[v['step'] for v in selected[0]['validation_curve']]
        y=np.asarray([[v['object_r2'] for v in r['validation_curve']] for r in selected])
        mean=y.mean(0);sd=y.std(0,ddof=1) if n>1 else np.zeros_like(mean)
        axes[0].fill_between(x,mean-sd,mean+sd,color=color,alpha=.12,linewidth=0)
        axes[0].plot(x,mean,color=color,lw=1.8 if method=='mh_svreg' else 1.4)
        axes[0].text(2050,mean[-1]+offset,method,color=color,va='center',fontsize=9)
        recovered=np.asarray([[v['object_r2']>=.7 and v['arm_r2']>=.7 for v in r['validation_curve']] for r in selected])
        # Instantaneous readability is explicitly separate from two-log recovery.
        proportion=recovered.mean(0)
        z=1.95996398454;den=1+z*z/n
        center=(proportion+z*z/(2*n))/den
        half=z*np.sqrt(proportion*(1-proportion)/n+z*z/(4*n*n))/den
        axes[1].fill_between(x,center-half,center+half,color=color,alpha=.1,linewidth=0)
        axes[1].plot(x,proportion,color=color,lw=1.8 if method=='mh_svreg' else 1.4)
        axes[1].text(2050,proportion[-1]+offset,method,color=color,va='center',fontsize=9)
    axes[0].axhline(.7,ls='--',color='#8A9096',lw=.9)
    axes[0].text(30,.71,'Readability threshold 0.7',color='#5F656B',fontsize=8)
    axes[0].set(ylabel='Validation object R²',title='Mean ±1 SD across selected donors')
    axes[1].set(ylabel='Fraction readable with arm retained',title='Instantaneous validation readability; 95% Wilson bands',ylim=(-.05,1.08))
    for ax in axes:ax.set(xlabel='Updates after intervention',xlim=(0,2450));ax.grid(alpha=.2);ax.set_xticks([0,400,800,1200,1600,2000])
    fig.text(.5,.015,f'400 candidate seeds · selected n={n} · k=4 · physical GPU 1 (L20Y) · lr .003 · batch 64 · 2,000 rescue updates',ha='center',fontsize=8,color='#5F656B')
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(output/'rescue_curves.png',dpi=180);fig.savefig(output/'rescue_curves.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('runs/mh_final_gate'))
    p.add_argument('--output',type=Path,default=Path('docs/mh_peira/final_gate_evidence'))
    args=p.parse_args();render(args.root.resolve(),args.output.resolve())
