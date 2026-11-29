import json
from pathlib import Path
import numpy as np
from bc_corrected16.pipeline import prepare,corrected_buffer
prepare('TrainingData/CorrectedBC16/SmokeRaw/BC16Smoke.demo','TrainingData/CorrectedBC16/SmokeCorrected.npz',1)
reports=[]
for dataset,folder in [('TrainingData/CorrectedBC16/CCWEmphasisActions.npz','Diagnostics/20261124-172728'),('TrainingData/CorrectedBC16/SmokeCorrected.npz','Diagnostics/20261124-210114')]:
 traces={};ends=[]
 for file in Path(folder).glob('*.jsonl'):
  for line in file.open():
   r=json.loads(line)
   if r['kind']=='step':traces.setdefault(r['episode'],[]).append(r)
   else:ends.append(r)
 def observation(r):
  v=[]
  for k,j in [('agent',None),('ball','agent'),('goal','ball'),('velocity',None),('ballVelocity',None)]:v += [(r[k][axis]-(r[j][axis] if j else 0))/5 for axis in ['x','z']]
  return v
 matrices={i:(np.array([observation(r) for r in rows]),np.array([[r['actionX'],r['actionZ']] for r in rows])) for i,rows in traces.items()}
 data=np.load(dataset,allow_pickle=False);oe=[];ae=[];unique=set()
 for x,y,i,j in zip(data['observations'],data['environment_actions'],data['episode_ids'],data['record_indices']):
  unique.add((int(i),int(j)));ox,acts=matrices[int(i)];idx=int(((ox-x)**2).sum(axis=1).argmin());oe.append(float(np.linalg.norm(ox[idx]-x)));executed=np.clip(3*y,-3,3)/3;ae.append(float(np.max(np.abs(acts[idx]-executed))))
 assert max(ae)<1e-5
 side={}
 for e in ends:
  side.setdefault('ccw' if e['startAngle']>0 else 'cw',[]).append(e)
 report=dict(dataset=dataset,folder=folder,weighted_pairs=len(ae),unique_pairs=len(unique),action_max_error=max(ae),all_executed_actions_match=True,observation_error_median=float(np.median(oe)),observation_error_max=max(oe),episodes=len(ends),successes=sum(e['success'] for e in ends),by_side={k:{'n':len(es),'success':sum(e['success'] for e in es),'seconds':[e['t'] for e in es]} for k,es in side.items()})
 reports.append(report)
Path('Diagnostics/CorrectedBC16/trace_validation.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports,indent=2))
