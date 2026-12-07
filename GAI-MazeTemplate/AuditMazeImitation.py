"""Read-only held-out episode action error; never feeds an optimizer."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from MazeIntegratedPolicy import make_policy
from MazeProtectedRecovery import mean_action
R=Path('Diagnostics/ImitationOnly');C=Path('Diagnostics/TeacherCollection/imitation-only/development-high')
torch.set_num_threads(2)
rows=[];manifest=[]
for p in sorted(C.glob('*.json')):
    d=json.loads(p.read_text())
    if d['outcome']!='Goal':continue
    manifest.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),spawn=d['spawn'],seed=d['seed']))
    rows.extend((r['observations'],r['action'],d['spawn']) for r in d['rows'][2:])
assert len(list(C.glob('*.json')))==64
states=[('baseline',Path('Diagnostics/IntegratedGrowth/initial-policy.pt'))]+[(p.stem,p) for p in sorted(R.glob('round*.pt'))]
results=[]
for name,p in states:
    state=torch.load(p,weights_only=False);policy=make_policy(state if name=='baseline' else state['Policy']);errors=[]
    with torch.no_grad():
        for j in range(0,len(rows),512):
            batch=rows[j:j+512];obs=[torch.tensor(np.array([x[0][k] for x in batch]),dtype=torch.float32) for k in [0,1]];pred=mean_action(policy.actor,obs).numpy();target=np.array([x[1] for x in batch]);errors.extend(((pred-target)**2).mean(1).tolist())
    spawn=np.array([x[2] for x in rows]);errors=np.array(errors)
    results.append(dict(model=name,mse=float(errors.mean()),per_spawn={str(s):float(errors[spawn==s].mean()) for s in range(1,9)}))
(R/'heldout-action-audit.json').write_text(json.dumps(dict(successful_heldout_episodes=len(manifest),rows=len(rows),manifest=manifest,results=results,used_for_training=False,interpretation='Error against separate successful teacher actions only; not proof of rollout preservation'),indent=2))
print(json.dumps(results,indent=2))
