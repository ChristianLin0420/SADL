"""Full-parameter deterministic stationarity, separate from EMA dynamics."""
import argparse
import math
from pathlib import Path
import json
import time

import numpy as np
import torch

from mh_peira_svreg import SVRegLoss, direct_mh_peira_energy
from mh_peira_svreg.gpu_isolation import verify_gpu1
from .runner import EnsembleWorldModel, dataset_digest, source_digest, write_json
from .run_lockin_benchmark import cached_splits


def classify_point(gradient_norm, object_curvature, perturbation_deltas):
    stationary = math.isfinite(gradient_norm) and gradient_norm < 1e-6
    return dict(stationary=stationary, strict_saddle_evidence=bool(stationary and
                object_curvature < -1e-6 and min(perturbation_deltas, default=0) < 0))


def data_identity(datasets):
    return [dataset_digest(d) for d in datasets]


def analyze(dataset, seed, k, objective, device='cuda:0', iterations=1000):
    generator=torch.Generator(device=device).manual_seed(seed+80000)
    rng=np.random.default_rng(seed+82000)
    episodes=rng.integers(len(dataset['train']['observations']),size=64)
    times=rng.integers(dataset['train']['observations'].shape[1]-16,size=64)
    obs=torch.as_tensor(np.stack([dataset['train']['observations'][e,t:t+17] for e,t in zip(episodes,times)]),device=device,dtype=torch.float64)
    actions=torch.as_tensor(np.stack([dataset['train']['actions'][e,t:t+16] for e,t in zip(episodes,times)]),device=device,dtype=torch.float64)
    mixing=torch.as_tensor(dataset['train']['mixing'],device=device,dtype=torch.float64)
    model=EnsembleWorldModel([dataset],[seed],k,'biased').to(device).double()
    arm=torch.nn.Parameter(torch.randn(k,2,generator=generator,device=device,dtype=torch.float64)*.3)
    predictor=[p for name,p in model.named_parameters() if name!='encoder']
    directions=torch.randn(k,64,generator=generator,device=device,dtype=torch.float64)
    directions/=directions.norm(dim=0)
    svreg=SVRegLoss(eps=1e-8)
    horizons=(1,) if objective=='h1_joint' else (1,2,4,8)

    def loss(w):
        z=obs@w.T
        energy=direct_mh_peira_energy(z,horizons=horizons)
        if objective=='peira_only':
            return energy
        prediction=(model.predict(z[None],actions[None])[0]-z[:,1:]).square().mean()
        floor=svreg(z,directions=directions)
        return prediction+floor+(.1*energy if objective!='svreg' else 0)

    def optimize(parameters, weight, max_iter):
        opt=torch.optim.LBFGS(parameters,max_iter=max_iter,max_eval=max_iter*2,
                            tolerance_grad=1e-10,tolerance_change=1e-15,line_search_fn='strong_wolfe')
        calls=0
        def closure():
            nonlocal calls
            calls+=1; opt.zero_grad(set_to_none=True)
            value=loss(weight()); value.backward(); return value
        opt.step(closure)
        return dict(evaluations=calls,iterations=int(opt.state[parameters[0]].get('n_iter',0)))

    def diagnostics(w):
        w=w.detach().requires_grad_()
        grads=torch.autograd.grad(loss(w),(w,*predictor),allow_unused=True)
        norm=float(sum(g.square().sum() for g in grads if g is not None).sqrt())
        base=w.detach()
        def restricted(delta):
            return loss(base+delta.reshape(k,2)@mixing[:,2:4].T)
        zero=torch.zeros(k*2,device=device,dtype=torch.float64)
        hess=torch.autograd.functional.hessian(restricted,zero)
        values,vectors=torch.linalg.eigh((hess+hess.T)*.5)
        direction=vectors[:,0]
        base_loss=float(restricted(zero))
        perturbations=[]
        for eps in (1e-2,1e-3,1e-4):
            plus=float(restricted(eps*direction))-base_loss
            minus=float(restricted(-eps*direction))-base_loss
            perturbations.append(dict(eps=eps,plus=plus,minus=minus,even=(plus+minus)/2))
        with torch.no_grad():
            model.encoder.copy_(w[None])
        # evaluate() requires matching float64 observation tensors; explicit local probe below.
        from mh_peira_svreg.spectral_probes import heldout_r2
        train=dataset['probe_fit']; test=dataset['validation']
        a=train['observations'].reshape(-1,32)@w.detach().cpu().numpy().T
        b=test['observations'].reshape(-1,32)@w.detach().cpu().numpy().T
        y=train['states'].reshape(-1,8); target=test['states'].reshape(-1,8)
        return dict(loss=base_loss,gradient_norm=norm,encoder_gradient_norm=float(grads[0].norm()),
                    predictor_gradient_norm=float(sum(g.square().sum() for g in grads[1:] if g is not None).sqrt()) if any(g is not None for g in grads[1:]) else 0.,
                    object_eigenvalues=values.detach().cpu().tolist(),object_hessian_min=float(values[0]),
                    perturbations=perturbations,
                    validation_object_r2=heldout_r2(a,y[:,2:4],b,target[:,2:4]),
                    validation_arm_r2=heldout_r2(a,y[:,:2],b,target[:,:2]),
                    **classify_point(norm,float(values[0]),[min(p['plus'],p['minus']) for p in perturbations]))

    before=time.perf_counter()
    restricted_parameters=[arm]+([] if objective=='peira_only' else predictor)
    arm_termination=optimize(restricted_parameters,lambda:arm@mixing[:,:2].T,200)
    constrained=diagnostics(arm@mixing[:,:2].T)
    # diagnostics copied the candidate into the unconstrained encoder.
    parameters=[model.encoder]+([] if objective=='peira_only' else predictor)
    full_termination=optimize(parameters,lambda:model.encoder[0],iterations)
    full=diagnostics(model.encoder[0])
    return dict(seed=seed,k=k,objective=objective,constrained=constrained,full=full,
                arm_termination=arm_termination,full_termination=full_termination,seconds=time.perf_counter()-before,
                caveat='Fixed finite training moments and projection directions; all 32 encoder columns and predictor parameters relaxed. Object-subspace Hessian does not certify a local minimum or an EMA theorem.')


def run(root,data_root,seeds=range(20,25),dimensions=(4,6),iterations=1000):
    torch.set_num_threads(1); root.mkdir(parents=True,exist_ok=True)
    write_json(root/'gpu_receipt.json',verify_gpu1())
    datasets=[cached_splits(data_root,seed) for seed in seeds]
    frozen=dict(source_digest=source_digest(),seeds=list(seeds),dimensions=list(dimensions),iterations=iterations,data_identity=data_identity(datasets),
                objectives=['svreg','h1_joint','mh_joint','peira_only'],windows=64,directions=64,precision='float64')
    path=root/'frozen_protocol.json'
    if path.exists() and json.loads(path.read_text())!=frozen:
        raise ValueError('stationarity contract changed')
    write_json(path,frozen)
    rows=[]
    for seed,dataset in zip(seeds,datasets):
        for k in dimensions:
            for objective in frozen['objectives']:
                output=root/f'seed{seed}_k{k}_{objective}.json'
                if output.exists():
                    row=json.loads(output.read_text())
                else:
                    row=analyze(dataset,seed,k,objective,iterations=iterations)
                    write_json(output,row)
                rows.append(row);write_json(root/'stationarity_results.json',rows)
                print(f'stationarity {len(rows)}/40 seed={seed} k={k} {objective}: gradient={row["full"]["gradient_norm"]:.3g} objectR2={row["full"]["validation_object_r2"]:.3f}',flush=True)
    write_json(root/'STATIONARITY_COMPLETE.json',dict(candidates=len(rows),stationary=sum(r['full']['stationary'] for r in rows),
        saddles=sum(r['full']['strict_saddle_evidence'] for r in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('runs/mh_rescue/stationarity'))
    p.add_argument('--data-root',type=Path,default=Path('runs/mh_rescue'))
    args=p.parse_args();run(args.output.resolve(),args.data_root.resolve())
