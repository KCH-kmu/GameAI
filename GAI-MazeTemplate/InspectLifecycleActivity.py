"""Read-only effectiveness audit of recorded recovery-mode actions; no fitting."""
import sys,json
from pathlib import Path
import numpy as np,torch
from TrainRecoveryLifecycle import build,R,C,read,save
from MazeScopedCorrection import features
from MazeAppliedMovementLoss import applied_movement
torch.set_num_threads(2)
i=int(sys.argv[1]);p=build();p.actor.load_state_dict(torch.load(R/'initial20k.pt' if i==1 else R/f'r{i}/checkpoint.pt',weights_only=False)['Policy']);mu=p.actor.action_model._continuous_distribution.mu
items=[]
for path in (C/f'lifecycle/r{i}-recovery').glob('*.json'):
    d=read(path);rr=[r for r in d['rows'] if r['phase']=='model_recovery'];mode=[];spatial=[];effect=[];agreement=[]
    for j in range(0,len(rr),128):
        batch=rr[j:j+128];x,pred=features(p,[torch.tensor(np.array([r['observations'][k] for r in batch]),dtype=torch.float32) for k in [0,1]]);state=x[:,:-1]
        with torch.no_grad():
            g=mu.full.gate(state);base=mu.full.accepted(state)/3;mode.extend(x[:,-1].tolist());spatial.extend(g[:,0].tolist());effect.extend((applied_movement(pred)-applied_movement(base)).norm(dim=1).tolist());agreement.extend((applied_movement(pred)-torch.tensor(np.array([r['applied_movement'] for r in batch]))).abs().max(1).values.tolist())
    mode=np.array(mode);spatial=np.array(spatial);effect=np.array(effect)
    items.append(dict(case_id=d['case_id'],spawn=d['spawn'],outcome=d['outcome'],model_rows=len(rr),mode_on_rows=int((mode>0).sum()),mode_on_but_spatial_off=int(((mode>0)&(spatial<1e-5)).sum()),effective_action_changed_rows=int((effect>.001).sum()),mean_action_change=float(effect.mean()),max_action_change=float(effect.max()),max_model_log_error=float(max(agreement)),activations=rr[-1]['recovery_activations'],releases=rr[-1]['recovery_releases']))
summary=dict(round=i,cumulative_samples=i*20000,items=items,model_rows=sum(x['model_rows'] for x in items),mode_on_rows=sum(x['mode_on_rows'] for x in items),mode_on_but_spatial_off=sum(x['mode_on_but_spatial_off'] for x in items),effective_action_changed_rows=sum(x['effective_action_changed_rows'] for x in items))
save(R/f'r{i}/activity-audit.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='items'},indent=2))
