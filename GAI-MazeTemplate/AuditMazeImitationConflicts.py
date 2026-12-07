"""Training-only objective-gradient audit. No optimizer or parameter changes."""
import json
from pathlib import Path
import numpy as np,torch
from MazeIntegratedPolicy import make_policy
from MazeProtectedRecovery import mean_action
R=Path('Diagnostics/ImitationOnly');torch.set_num_threads(2)
state=torch.load('Diagnostics/IntegratedGrowth/initial-policy.pt',weights_only=False);p=make_policy(state);a=np.load(R/'train.npz');rng=np.random.default_rng(57101)
params=[x for x in p.actor.parameters() if x.requires_grad];gradients={};stats=[]
for s in range(1,9):
  for kind in [0,1]:
    pool=np.flatnonzero((a['spawn']==s)&(a['kind']==kind))
    if not len(pool):continue
    w=a['weight'][pool];ix=rng.choice(pool,512,p=w/w.sum());obs=[torch.tensor(a[k][ix]) for k in ['rays','vec']];target=torch.tensor(a['actions'][ix]);pred=mean_action(p.actor,obs);loss=(pred-target).square().mean()
    grads=torch.autograd.grad(loss,params);g=torch.cat([x.flatten() for x in grads]);gradients[s,kind]=g
    stats.append(dict(spawn=s,kind=kind,mse=float(loss.detach()),gradient_norm=float(g.norm())))
def cosine(x,y):return float(torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20))
within=[dict(spawn=s,normal_recovery_cosine=cosine(gradients[s,0],gradients[s,1])) for s in range(1,9) if (s,1) in gradients]
combined={s:gradients[s,0]*.8+gradients.get((s,1),gradients[s,0])*.2 for s in range(1,9)}
cross=[dict(a=s,b=t,cosine=cosine(combined[s],combined[t])) for s in range(1,9) for t in range(s+1,9)]
result=dict(initial_policy_unchanged=all(torch.equal(v,p.actor.state_dict()[k]) for k,v in state.items()),optimizer_steps=0,source='TRAIN only, fixed sample of512 per spawn/kind',statistics=stats,within_spawn=within,cross_spawn=cross,interpretation='Negative cosine indicates local conflicting gradients for this sampled initial state; not a causal rollout proof.')
(R/'gradient-conflicts.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(within_spawn=within,negative_cross_pairs=sum(x['cosine']<0 for x in cross),total_cross_pairs=len(cross)),indent=2))
