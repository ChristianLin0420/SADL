import copy
import importlib

import pytest
import torch


def api():
    return importlib.import_module('experiments.linear_dynamics.run_final_gate')


def donor():
    from experiments.linear_dynamics.run_rescue import parameter_hash
    model=torch.nn.Linear(2,2)
    optimizer=torch.optim.Adam(model.parameters())
    model(torch.ones(1,2)).sum().backward();optimizer.step()
    # Replica-shaped state, including scalar Adam step and per-parameter moments.
    state=dict(model={'encoder':torch.arange(12.).reshape(3,2,2)},
               optimizer={'state':{0:{'step':torch.tensor(2000.),'exp_avg':torch.arange(12.).reshape(3,2,2),
                                      'exp_avg_sq':torch.ones(3,2,2)}},'param_groups':[{'params':[0],'lr':.01}]},
               sampling=torch.Generator().manual_seed(10).get_state(),projection=torch.Generator().manual_seed(11).get_state(),
               eligible=[False,True,True],curves=[[dict(step=t,object_r2=.9 if t==0 else .2,arm_r2=.9)
                   for t in range(0,2001,100)] for _ in range(3)],
               test=[dict(object_r2=x,arm_r2=.9) for x in (.9,.95,.1)],step=2000,
               contract={'seeds':[40,41,42],'datasets':['a','b','c']})
    return state


def test_bank_uses_validation_only_and_requires_complete_fixed_pool(tmp_path):
    d=donor()
    bank=api().bank_entries(d,'cohort40')
    assert [r['seed'] for r in bank if r['eligible']]==[40,41,42]
    changed=copy.deepcopy(d);changed['test']=[dict(object_r2=-100)]*3
    assert api().bank_entries(changed,'cohort40')==bank
    with pytest.raises(ValueError,match='candidate pool'):
        api().freeze_bank(tmp_path,bank,[40,41,42,43],{'source':'x'})
    saved=api().freeze_bank(tmp_path,bank,[40,41,42],{'source':'x'})
    assert api().freeze_bank(tmp_path,bank,[40,41,42],{'source':'x'})==saved
    bank[0]['eligible']=False
    with pytest.raises(ValueError,match='frozen bank'):
        api().freeze_bank(tmp_path,bank,[40,41,42],{'source':'x'})


def test_selected_checkpoint_slices_parameters_and_adam_but_preserves_rng():
    d=donor();selected=api().select_replicas(d,[2,0])
    assert torch.equal(selected['model']['encoder'],d['model']['encoder'][[2,0]])
    assert torch.equal(selected['optimizer']['state'][0]['exp_avg'],d['optimizer']['state'][0]['exp_avg'][[2,0]])
    assert selected['optimizer']['state'][0]['step']==2000
    assert torch.equal(selected['sampling'],d['sampling'])
    assert torch.equal(selected['projection'],d['projection'])
    assert selected['contract']['seeds']==[42,40]
    selected['model']['encoder'].add_(1)
    assert not torch.equal(selected['model']['encoder'],d['model']['encoder'][[2,0]])
    with pytest.raises(ValueError):api().select_replicas(d,[0,0])


def test_manifest_must_exist_before_any_rescue_and_rejects_changed_donor(tmp_path):
    d=donor()
    with pytest.raises(ValueError,match='frozen bank'):
        api().verify_bank(tmp_path,[api().bank_entries(d,'cohort40')])
    entries=api().bank_entries(d,'cohort40')
    api().freeze_bank(tmp_path,entries,[40,41,42],{'source':'x'})
    api().verify_bank(tmp_path,[entries])
    d['optimizer']['state'][0]['exp_avg'].add_(1)
    with pytest.raises(ValueError,match='donor'):
        api().verify_bank(tmp_path,[api().bank_entries(d,'cohort40')])


def test_final_statistics_require_complete_pairs_and_meaningful_gain():
    def rows(delta,n=20):
        return [dict(seed=s,method=m,test=dict(object_r2=(.3 if m=='svreg' else .95)+(delta if m=='mh_svreg' else 0),
                      arm_r2=.99,effective_rank=3.,jaggedness=3.5,arm_distance_rho=.7),
                     recovery_step=None if m=='svreg' else 200,
                     validation_curve=[dict(step=t,object_r2=.1 if t==0 or m=='svreg' else .95,arm_r2=.99)
                                       for t in range(0,2001,100)]) for s in range(n) for m in ('svreg','h1_svreg','mh_svreg')]
    stats=api().final_statistics(rows(0),list(range(20)))
    assert stats['peira_rescue_supported']
    assert not stats['meaningful_mh_benefit']
    assert api().final_statistics(rows(.02),list(range(20)))['meaningful_mh_benefit']
    assert not api().final_statistics(rows(.02,2),[0,1])['meaningful_mh_benefit']
    with pytest.raises(ValueError,match='complete'):
        api().final_statistics(rows(0)[:-1],list(range(20)))
    assert not api().final_statistics([],[])['peira_rescue_supported']


def test_sliced_real_checkpoint_runs_all_three_matched_continuations(tmp_path):
    from experiments.linear_dynamics.env import generate, observation_mixing, DynamicsConfig
    from experiments.linear_dynamics.run_rescue import phase
    seeds=[110,111,112]
    datasets=[{name:generate(s+i*100,2,20,mixing=observation_mixing(s),config=DynamicsConfig(burnin=2))
               for i,name in enumerate(('train','validation','probe_fit','test'))} for s in seeds]
    config=dict(steps=2,lr=.003,alpha=.1,svreg_weight=1.,batch_size=2,log_every=1)
    d=phase(datasets,seeds,4,'svreg',config,tmp_path/'donor',device='cpu')
    selected=api().select_replicas(d,[2,0]);selected['eligible']=[True,True]
    api().verify_selected_data(selected,[datasets[2],datasets[0]])
    changed=copy.deepcopy(datasets[2]);changed['train']['observations'].flat[0]+=1
    with pytest.raises(ValueError,match='selected donor data'):
        api().verify_selected_data(selected,[changed,datasets[0]])
    arms=[phase([datasets[2],datasets[0]],[112,110],4,m,config,tmp_path/m,donor=selected,device='cpu')
          for m in ('svreg','h1_svreg','mh_svreg')]
    for arm in arms:
        assert arm['start_model_hash']==selected['final_model_hash']
        assert all(float(state['step'])==4 for state in arm['optimizer']['state'].values())
        assert torch.equal(arms[0]['sampling'],arm['sampling'])
        assert torch.equal(arms[0]['projection'],arm['projection'])
    assert arms[1]['peira']['sigma'].shape[:2]==(1,2)
    assert arms[2]['peira']['sigma'].shape[:2]==(4,2)


def test_invalid_validation_grid_and_nonfinite_scores_fail_explicitly():
    d=donor()
    for bad in ('nan','missing','duplicate'):
        changed=copy.deepcopy(d)
        if bad=='nan':changed['curves'][0][-1]['object_r2']=float('nan')
        elif bad=='missing':changed['curves'][0].pop(1)
        else:changed['curves'][0].insert(0,changed['curves'][0][0])
        with pytest.raises(ValueError,match='validation'):
            api().bank_entries(changed,'cohort40')


def test_resume_at_step_zero_does_not_duplicate_initial_log(tmp_path,monkeypatch):
    from experiments.linear_dynamics.env import generate,observation_mixing,DynamicsConfig
    from experiments.linear_dynamics.run_rescue import phase
    data={name:generate(900+i,2,20,mixing=observation_mixing(900),config=DynamicsConfig(burnin=2))
          for i,name in enumerate(('train','validation','probe_fit','test'))}
    config=dict(steps=2,lr=.003,alpha=.1,svreg_weight=1.,batch_size=2,log_every=1)
    def crash(*args,**kwargs):raise RuntimeError('simulated interruption')
    with monkeypatch.context() as context:
        context.setattr(torch.optim.Adam,'step',crash)
        with pytest.raises(RuntimeError,match='simulated interruption'):
            phase([data],[900],4,'svreg',config,tmp_path/'resumed',device='cpu')
    resumed=phase([data],[900],4,'svreg',config,tmp_path/'resumed',device='cpu')
    direct=phase([data],[900],4,'svreg',config,tmp_path/'direct',device='cpu')
    assert [r['step'] for r in resumed['curves'][0]]==[0,1,2]
    assert resumed['final_model_hash']==direct['final_model_hash']
    assert torch.equal(resumed['sampling'],direct['sampling'])


def test_report_module_compiles():
    import py_compile
    from pathlib import Path
    py_compile.compile(str(Path(__file__).resolve().parents[1]/'tools/report_final_gate.py'),doraise=True)


def test_report_authenticates_recovery_baseline_method_and_seed_order():
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('final_report',Path(__file__).resolve().parents[1]/'tools/report_final_gate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    curve=[dict(step=t,object_r2=.1 if t==0 else .95,arm_r2=.99) for t in range(0,2001,100)]
    state=dict(contract=dict(method='mh_svreg',seeds=[40,42]),curves=[curve,curve],
               test=[dict(object_r2=.95,arm_r2=.99)]*2)
    parent=dict(test=[dict(object_r2=.1,arm_r2=.99)]*3)
    row=dict(seed=40,method='mh_svreg',test=state['test'][0],validation_curve=curve,
             donor_test=parent['test'][0],recovery_step=200)
    module.validate_exported_row(row,state,parent,0,0,'mh_svreg',[40,42])
    for key,value in (('recovery_step',300),('donor_test',dict(object_r2=.9,arm_r2=.99))):
        changed=copy.deepcopy(row);changed[key]=value
        with pytest.raises(ValueError,match='exported'):
            module.validate_exported_row(changed,state,parent,0,0,'mh_svreg',[40,42])
    for key,value in (('method','h1_svreg'),('seeds',[42,40])):
        changed=copy.deepcopy(state);changed['contract'][key]=value
        with pytest.raises(ValueError,match='checkpoint'):
            module.validate_exported_row(row,changed,parent,0,0,'mh_svreg',[40,42])
