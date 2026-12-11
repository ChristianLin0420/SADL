"""Build review artifacts exclusively from completed frozen extension outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def report(root, output):
    output.mkdir(parents=True,exist_ok=True)
    read=lambda p:json.loads(p.read_text())
    rows=read(root/'rescue_results.json'); donors=read(root/'donors.json')
    stats=read(root/'rescue_statistics.json')
    stationary=read(root/'stationarity_cpu'/'stationarity_results.json')
    assert len(rows)==120 and len(donors)==40 and len(stationary)==40
    paths=['rescue_results.json','donors.json','rescue_statistics.json','frozen_protocol.json','gpu_receipt.json','RESCUE_COMPLETE.json']
    for name in paths:
        (output/name).write_bytes((root/name).read_bytes())
    for name in ['stationarity_results.json','frozen_protocol.json','STATIONARITY_COMPLETE.json']:
        (output/('stationarity_'+name)).write_bytes((root/'stationarity_cpu'/name).read_bytes())
    with (output/'rescue_per_seed.csv').open('w',newline='') as file:
        fields=['seed','k','method','eligible','donor_test_object_r2','object_r2','arm_r2','effective_rank','jaggedness','recovery_step']
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for r in rows:
            donor=next(d for d in donors if d['seed']==r['seed'] and d['k']==r['k'])
            writer.writerow(dict(seed=r['seed'],k=r['k'],method=r['method'],eligible=r['eligible'],
                donor_test_object_r2=donor['test']['object_r2'],recovery_step=r['recovery_step'],
                **{f:r['test'][f] for f in fields[5:-1]}))
    lines=['# Post-collapse rescue and stationarity results','',
        'Parent Gate 0–1 results are unchanged. Fresh seeds 20–39, k=4/6; 40 donor runs and 120 matched continuations. '
        'All continuations use the same donor parameters, Adam moments, sample/projection streams, lr=.003, SVReg=1, '
        '2,000 updates and batch=64. H1 and MH differ only in horizons, with alpha=.1. No visual training.','',
        '## Validation-selected donors','',
        '| k | Attempts | Eligible | Eligible also collapsed on test at intervention |','|---:|---:|---:|---:|']
    for k in (4,6):
        chosen=[d for d in donors if d['k']==k and d['eligible']]
        test_failed=sum(d['test']['object_r2']<.7 and d['test']['arm_r2']>=.7 for d in chosen)
        lines.append(f'| {k} | 20 | {len(chosen)} | {test_failed} |')
    lines+=['','Eligible means initially readable validation object content followed by object R²<.7 and arm R²≥.7 at both final donor logs. '
        'Test scores never selected donors. All attempted seeds and unselected controls are retained.','',
        '## Primary results: eligible donors only','',
        '| k | Method | n | Final object R² [95% interval] | Final test readability + arm retention | Sustained validation recovery | Restricted mean time (updates) |',
        '|---:|---|---:|---|---:|---:|---:|']
    for g in stats['groups']:
        x=g['object_r2']; score=f"{x['mean']:.4f} [{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]" if x else 'NA'
        time=f"{g['restricted_time_mean']:.0f}" if x else 'NA'
        lines.append(f"| {g['k']} | {g['method']} | {g['eligible']} | {score} | {g['final_test_readable_with_arm']} | {g['validation_recovered']} | {time} |")
    lines+=['','Nonrecoveries are censored at 2,000 updates in restricted time. Validation recovery requires arm and object R²≥.7 at two consecutive logs. '
            'Endpoint test readability is a separate outcome. No superiority claim is made with fewer than five eligible seeds per dimension.','']
    for p in stats['paired']:
        d=p['object_r2_delta']
        if d:
            lines.append(f"- k={p['k']}, {p['contrast']}: Δ={d['mean']:+.4g}, 95% paired bootstrap [{d['ci95'][0]:+.4g}, {d['ci95'][1]:+.4g}], n={d['n']}.")
    lines+=['','### Individual eligible checkpoints','',
        '| Seed | k | Donor test object R² | Continued SVReg | H1 + SVReg | MH + SVReg |',
        '|---:|---:|---:|---:|---:|---:|']
    for donor in [d for d in donors if d['eligible']]:
        endpoint={r['method']:r['test']['object_r2'] for r in rows if r['seed']==donor['seed'] and r['k']==donor['k']}
        lines.append(f"| {donor['seed']} | {donor['k']} | {donor['test']['object_r2']:.4f} | {endpoint['svreg']:.4f} | {endpoint['h1_svreg']:.4f} | {endpoint['mh_svreg']:.4f} |")
    lines+=['','Intervals use 10,000 paired seed resamples and are unadjusted for multiple comparisons; small eligible samples limit inference.','',
        '## Full-parameter stationarity','',
        'Forty deterministic float64 analyses on the remote CPU: seeds 20–24 × k=4/6 × four objectives. Partial GPU analyses are excluded; CPU-generated fixed projection directions use the same seeds but differ from GPU RNG draws. Each starts at an arm-constrained candidate and then relaxes '
        'all encoder and predictor parameters with up to 1,000 full-batch L-BFGS iterations. Stationarity threshold: full gradient norm <1e-6.','',
        '| Objective | Candidates | Constrained stationary | Relaxed stationary | Relaxed stationary with object R²<.7 | Verified object-direction saddles |',
        '|---|---:|---:|---:|---:|---:|']
    for objective in ['svreg','h1_joint','mh_joint','peira_only']:
        group=[r for r in stationary if r['objective']==objective]
        lines.append(f"| {objective} | {len(group)} | {sum(r['constrained']['stationary'] for r in group)} | {sum(r['full']['stationary'] for r in group)} | {sum(r['full']['stationary'] and r['full']['validation_object_r2']<.7 for r in group)} | {sum(r['full']['strict_saddle_evidence'] for r in group)} |")
    lines+=['','| Objective | Relaxed full-gradient norm range | Relaxed validation object R² range |',
            '|---|---|---|']
    for objective in ['svreg','h1_joint','mh_joint','peira_only']:
        group=[r for r in stationary if r['objective']==objective]
        g=[r['full']['gradient_norm'] for r in group];v=[r['full']['validation_object_r2'] for r in group]
        lines.append(f'| {objective} | {min(g):.3g}–{max(g):.3g} | {min(v):.4f}–{max(v):.4f} |')
    lines+=['','Exact object-subspace Hessians include differentiable solve derivatives; one-sided and symmetric finite perturbations are recorded at 1e-2, 1e-3 and 1e-4. '
        'A negative restricted eigenvalue at a nonstationary point is not saddle evidence. Positive object curvature does not certify a full local minimum. '
        'L-BFGS follows descent and is not an exhaustive stationary-point search. Fixed projections and current moments differ from stochastic EMA training.','',
        '## Review decision','',
        'Keep visual training on hold. Interpret rescue versus SVReg separately from MH versus H1, and distinguish low-gradient candidates from verified stationary points. '
        'The evidence here is finite-sample synthetic evidence, not a general landscape theorem.','']
    (output/'RESULTS.md').write_text('\n'.join(lines))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
    for ax,k in zip(axes,(4,6)):
        chosen=[d for d in donors if d['k']==k and d['eligible']]
        indices=[i for i,d in enumerate([d for d in donors if d['k']==k]) if d['eligible']]
        for method,color in [('svreg','#787E85'),('h1_svreg','#20242A'),('mh_svreg','#3A6183')]:
            curves=read(root/f'k{k}'/method/'validation_curves.json')
            (output/f'k{k}_{method}_validation_curves.json').write_text(json.dumps(curves,indent=2)+'\n')
            if not indices:
                continue
            x=[r['step'] for r in curves[0]]
            y=np.array([[r['object_r2'] for r in curves[i]] for i in indices])
            mean=y.mean(0);sd=y.std(0,ddof=1) if len(y)>1 else np.zeros_like(mean)
            ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.12,linewidth=0)
            ax.plot(x,mean,color=color,label=method,lw=1.8 if method=='mh_svreg' else 1.4)
        ax.axhline(.7,color='#8A9096',ls='--',lw=.9,label='Recovery threshold 0.7')
        ax.set(title=f'k={k}, eligible n={len(chosen)}/20',xlabel='Updates after intervention',ylabel='Validation object R²')
        ax.set_xlim(0,2000)
        if not indices:
            ax.text(.5,.4,'No eligible checkpoints\nNo rescue estimate',transform=ax.transAxes,ha='center',color='#5F656B')
        ax.grid(alpha=.2)
        if indices:
            ax.text(1980,.96,'H1 ≈ MH',ha='right',va='top',color='#3A6183')
            ax.text(1980,mean[-1]-.08,'MH',ha='right',va='top',color='#3A6183',fontsize=8)
            baseline_curve=read(root/f'k{k}'/'svreg'/'validation_curves.json')
            baseline_mean=np.mean([baseline_curve[i][-1]['object_r2'] for i in indices])
            ax.text(1980,baseline_mean-.03,'SVReg',ha='right',va='top',color='#787E85')
    fig.text(.5,.015,'Fresh seeds 20–39 · validation-selected donors · mean ±1 SD · physical GPU 1 (L20Y) · batch 64 · log interval 100',ha='center',fontsize=8,color='#5F656B')
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(output/'rescue_curves.png',dpi=180);fig.savefig(output/'rescue_curves.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('runs/mh_rescue'))
    p.add_argument('--output',type=Path,default=Path('docs/mh_peira/rescue_evidence'))
    args=p.parse_args();report(args.root,args.output)
