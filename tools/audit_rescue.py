"""Check matched checkpoint/stream invariants and completed evidence counts."""
import json
from pathlib import Path
import torch
from experiments.linear_dynamics.run_rescue import donor_identity, eligible_donor
from experiments.linear_dynamics.run_stationarity import classify_point
from experiments.linear_dynamics.runner import source_digest, write_json


root=Path('runs/mh_rescue')
load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
rows=json.loads((root/'rescue_results.json').read_text())
assert len(rows)==120 and len({(r['seed'],r['k'],r['method']) for r in rows})==120
eligible={}
for k in (4,6):
    donor=load(root/f'k{k}'/'donor/last.pt')
    assert donor['contract']['source']==source_digest()
    assert donor['eligible']==[eligible_donor(c[0],c[-2:]) for c in donor['curves']]
    eligible[k]=sum(donor['eligible'])
    continuations=[load(root/f'k{k}'/method/'last.pt') for method in ('svreg','h1_svreg','mh_svreg')]
    for state in continuations:
        assert state['step']==2000
        assert state['contract']['donor_hash']==donor_identity(donor)
        assert state['start_model_hash']==donor['final_model_hash']
        for a,b in zip(state['curves'],donor['curves']):
            assert {x:y for x,y in a[0].items() if x!='step'}=={x:y for x,y in b[-1].items() if x!='step'}
        assert all(float(x['step'])==4000 for x in state['optimizer']['state'].values())
    for name in ('sampling','projection'):
        assert all(torch.equal(continuations[0][name],s[name]) for s in continuations[1:])
    assert continuations[1]['peira']['sigma'].shape[0]==1
    assert continuations[2]['peira']['sigma'].shape[0]==4
stationarity=json.loads((root/'stationarity_cpu/stationarity_results.json').read_text())
assert len(stationarity)==40
for row in stationarity:
    for which in ('constrained','full'):
        r=row[which]
        expected=classify_point(r['gradient_norm'],r['object_hessian_min'],[min(p['plus'],p['minus']) for p in r['perturbations']])
        assert all(r[key]==value for key,value in expected.items())
receipt=dict(interventions=120,donors=40,eligible_by_dimension=eligible,stationarity_candidates=40,
             start_parameters_matched=True,donor_optimizer_rng_contracts_matched=True,
             terminal_sampling_projection_streams_matched=True,stationarity_labels_recomputed=True,
             source_digest=source_digest())
write_json(Path('docs/mh_peira/rescue_evidence/audit.json'),receipt)
print(json.dumps(receipt))
