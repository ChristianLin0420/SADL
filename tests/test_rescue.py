import copy
import importlib

import numpy as np
import torch
import pytest


def api():
    return importlib.import_module('experiments.linear_dynamics.run_rescue')


def test_eligibility_uses_validation_and_requires_prior_readability():
    good = dict(arm_r2=.95, object_r2=.1)
    assert api().eligible_donor(dict(object_r2=.8), [good, good])
    assert not api().eligible_donor(dict(object_r2=.1), [good, good])
    assert not api().eligible_donor(dict(object_r2=.8), [good])
    assert not api().eligible_donor(dict(object_r2=.8), [good, dict(arm_r2=.2, object_r2=.1)])
    assert not api().eligible_donor(dict(object_r2=.8), [good, dict(arm_r2=.95, object_r2=.8)])


def test_branch_restores_identical_parameters_optimizer_and_streams():
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    model(torch.ones(1, 2)).sum().backward(); opt.step()
    sample = torch.Generator().manual_seed(19)
    project = torch.Generator().manual_seed(20)
    state = copy.deepcopy(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                               sampling=sample.get_state(), projection=project.get_state()))
    for _ in range(2):
        with torch.no_grad():
            model.weight.add_(100)
        api().restore_donor(model, opt, sample, project, state, .003)
        assert torch.equal(model.weight, state['model']['weight'])
        assert opt.param_groups[0]['lr'] == .003
        assert torch.equal(next(iter(opt.state.values()))['exp_avg'], next(iter(state['optimizer']['state'].values()))['exp_avg'])
        assert torch.equal(torch.rand(3, generator=sample), torch.rand(3, generator=torch.Generator().set_state(state['sampling'])))


def test_sustained_recovery_requires_arm_and_two_consecutive_snapshots():
    rows = [dict(step=0, object_r2=.1, arm_r2=.9), dict(step=100, object_r2=.8, arm_r2=.9),
            dict(step=200, object_r2=.8, arm_r2=.1), dict(step=300, object_r2=.8, arm_r2=.9),
            dict(step=400, object_r2=.8, arm_r2=.9)]
    assert api().recovery_time(rows) == 400
    assert api().recovery_time(rows[:3]) is None


def test_stationarity_requires_full_gradient_and_actual_descent():
    m = importlib.import_module('experiments.linear_dynamics.run_stationarity')
    assert not m.classify_point(.01, -.1, [-.001])['strict_saddle_evidence']
    assert not m.classify_point(0., -.1, [.001])['strict_saddle_evidence']
    assert m.classify_point(0., -.1, [-.001])['strict_saddle_evidence']
    assert not m.classify_point(float('nan'), -.1, [-.001])['stationary']


def test_phase_recovers_interruption_after_last_validation(tmp_path):
    from experiments.linear_dynamics.env import generate, observation_mixing, DynamicsConfig
    mixing = observation_mixing(123)
    data = {name: generate(123+i, 2, 20, mixing=mixing, config=DynamicsConfig(burnin=2))
            for i, name in enumerate(('train', 'validation', 'probe_fit', 'test'))}
    config = dict(steps=2, lr=.003, alpha=.1, svreg_weight=1., batch_size=2, log_every=1)
    original = api().phase([data], [123], 4, 'svreg', config, tmp_path, device='cpu')
    interrupted = copy.deepcopy(original)
    del interrupted['test']
    torch.save(interrupted, tmp_path/'last.pt')
    resumed = api().phase([data], [123], 4, 'svreg', config, tmp_path, device='cpu')
    assert resumed['test'] == original['test']
    assert resumed['curves'] == original['curves']
    assert resumed['final_model_hash'] == original['final_model_hash']
    branch = tmp_path/'intervention'
    api().phase([data],[123],4,'h1_svreg',config,branch,donor=original,device='cpu')
    for field in ('sampling','optimizer','eligible'):
        changed=copy.deepcopy(original)
        if field=='sampling': changed[field]=torch.Generator().manual_seed(99).get_state()
        elif field=='eligible': changed[field]=[not changed[field][0]]
        else: next(iter(changed[field]['state'].values()))['exp_avg'].add_(1)
        with pytest.raises(ValueError,match='changed rescue contract'):
            api().phase([data],[123],4,'h1_svreg',config,branch,donor=changed,device='cpu')


def test_donor_identity_covers_optimizer_rng_and_eligibility():
    state = dict(model={'w':torch.ones(2)}, optimizer={'moment':torch.zeros(2)},
                 sampling=torch.tensor([1,2]),projection=torch.tensor([3,4]),eligible=[True])
    original = api().donor_identity(state)
    for key in ('optimizer','sampling','projection','eligible'):
        changed = copy.deepcopy(state)
        if key == 'optimizer': changed[key]['moment'].add_(1)
        elif key == 'eligible': changed[key]=[False]
        else: changed[key].add_(1)
        assert api().donor_identity(changed) != original


def test_stationarity_identity_covers_training_and_probe_data(tmp_path,monkeypatch):
    from experiments.linear_dynamics.env import generate, observation_mixing, DynamicsConfig
    from experiments.linear_dynamics.run_stationarity import data_identity
    data = {name:generate(123+i,2,20,mixing=observation_mixing(123),config=DynamicsConfig(burnin=2))
            for i,name in enumerate(('train','validation','probe_fit','test'))}
    original = data_identity([data])
    for split,key in (('train','observations'),('probe_fit','states')):
        changed=copy.deepcopy(data);changed[split][key].flat[0]+=1
        assert data_identity([changed]) != original
    import experiments.linear_dynamics.run_stationarity as m
    monkeypatch.setattr(m,'verify_gpu1',lambda:dict(physical_gpu=1))
    monkeypatch.setattr(m,'cached_splits',lambda root,seed:data)
    m.run(tmp_path,tmp_path,seeds=[123],dimensions=())
    data['probe_fit']['states'].flat[0]+=1
    with pytest.raises(ValueError,match='stationarity contract changed'):
        m.run(tmp_path,tmp_path,seeds=[123],dimensions=())


def test_endpoint_readability_is_not_labeled_test_recovery():
    row=dict(k=4,seed=20,method='mh_svreg',eligible=True,recovery_step=100,
             test=dict(object_r2=.9,arm_r2=.9,effective_rank=3.))
    group=next(g for g in api().summary([row])['groups'] if g['method']=='mh_svreg')
    assert 'recovered' not in group
    assert group['final_test_readable_with_arm']==1
