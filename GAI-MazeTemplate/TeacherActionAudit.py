"""Forward passes only, on human TRAIN observations. Holdouts not loaded."""
import json,itertools,hashlib
from pathlib import Path
import torch,numpy as np
from MazeMemoryModel import policy,expand
from MazeLocalRecoveryModel import build,build_motion,build_rest,build_history
from MazeProtectedRecovery import mean_action
from TeacherSelectionAudit import ROOT
torch.set_num_threads(2)
x=dict(np.load('Diagnostics/HumanPilot/training.npz'));human_n=len(x['spawns']); provenance=[];extra=[]
for label,folder in [('local','candidates/local-fixed'),('late','late/late-fixed'),('rest','rest/rest-fixed'),('h80','baseline/after-fixed')]:
    for file in sorted((Path('Diagnostics/Human80kRepair')/folder).glob('*.json')):
        with file.open() as f:head=f.read(2000)
        if json.loads(head.split(',"rows":')[0]+'}')['slot']>=8:continue
        d=json.loads(file.read_text())
        for i,row in enumerate(d['rows'][::5]):
            if len(row['observations'])!=2:continue
            extra.append((row['observations'],d['spawn']))
            provenance.append(dict(path=str(file),row=i*5,outcome=d['outcome'],model=label))
for j,k in enumerate(['rays','vec']):x[k]=np.concatenate([x[k],np.array([a[j] for a,s in extra],dtype=np.float32)])
x['spawns']=np.concatenate([x['spawns'],np.array([s for a,s in extra])]);x['takes']=np.concatenate([x['takes'],np.full(len(extra),-1)])
obs=[torch.tensor(x[k],dtype=torch.float32) for k in ['rays','vec']]
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
base=load('results/MazeHumanGrowth100k/MazePurePolicy/MazePurePolicy-80000.pt')['Policy']
states={f'h{k}':f'results/MazeHumanGrowth100k/MazePurePolicy/MazePurePolicy-{k*1000}.pt' for k in [20,40,60,80,100]}
states.update(orbit='results/MazeOrbitStable_01/MazePurePolicy/checkpoint.pt',oldlate='results/MazeLate_01/MazePurePolicy/checkpoint.pt')
pred={};hashes={}
for name,path in states.items():
    p=policy();p.actor.load_state_dict(expand(load(path)['Policy']))
    p.actor.eval()
    with torch.no_grad():pred[name]=mean_action(p.actor,obs).numpy()
    hashes[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
for name in ['local','half','escape','rest','anchored','history','late']:
    path=f'Diagnostics/Human80kRepair/{"local" if name=="half" else name}-recovery-fit.pt'
    fn=build if name in ['local','half'] else build_motion if name=='escape' else build_history if name=='history' else build_rest
    p=fn(base,load(path),.5 if name=='half' else 1.)
    with torch.no_grad():pred[name]=mean_action(p.actor,obs).numpy()
    hashes[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
# Compare actual movement vectors after the same component and magnitude clamps.
for k,a in pred.items():
    a=np.clip(a,-1,1);pred[k]=a/np.maximum(1,np.linalg.norm(a,axis=1,keepdims=True))
rows=[]
for a,b in itertools.combinations(pred,2):
    aa,bb=pred[a],pred[b];na=np.linalg.norm(aa,axis=1);nb=np.linalg.norm(bb,axis=1)
    angle=np.degrees(np.arccos(np.clip((aa*bb).sum(1)/np.maximum(na*nb,1e-9),-1,1)))
    moving=(na>.05)&(nb>.05)
    for dataset in ['human_train','fixed_rollout_audit']:
      for spawn in range(1,9):
        mask=(x['spawns']==spawn)&((np.arange(len(x['spawns']))<human_n) if dataset=='human_train' else (np.arange(len(x['spawns']))>=human_n));valid=mask&moving;conf=valid&(angle>=60)
        rows.append(dict(a=a,b=b,spawn=spawn,dataset=dataset,n=int(mask.sum()),moving=int(valid.sum()),angle60=int(conf.sum()),angle120=int((valid&(angle>=120)).sum()),mean_l2=float(np.linalg.norm(aa[mask]-bb[mask],axis=1).mean()),example_rows=np.flatnonzero(conf)[:8].tolist()))
out=dict(training_steps=0,source='Human TRAIN plus full-observation fixed rollout audit, every fifth recorded decision; identical 250+242 observations for both teachers',human_n=human_n,rollout_n=len(extra),rollout_provenance=provenance,caveat='Prediction disagreement, not proof both teachers are valid at the queried state. Rows are temporally correlated; long timeouts overrepresented. Audit rollouts are not automatically approved training data. Excludes reserved holdouts.',pairs=rows,hashes=hashes)
(ROOT/'action-conflicts.json').write_text(json.dumps(out,indent=2))
np.savez_compressed(ROOT/'teacher-predictions.npz',**pred,spawns=x['spawns'],takes=x['takes'])
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
print('forward-only audit complete',len(pred),'teachers',len(rows),'pair/start comparisons; hashes unchanged')
