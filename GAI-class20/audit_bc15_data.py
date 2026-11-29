import json,math
from pathlib import Path
import numpy as np
from mlagents.trainers.demo_loader import load_demonstration
root=Path('Diagnostics/ActionBC15CauseAudit')
_,pairs,_=load_demonstration('TrainingData/SyntheticRoute09/SyntheticRoute09Validated.demo')
eps=[];cur=[]
for p in pairs:
 cur.append(p)
 if p.agent_info.done:eps.append(cur);cur=[]
traces={}
for l in Path('Diagnostics/20261124-172728/SyntheticRoute09.jsonl').open():
 r=json.loads(l)
 if r['kind']=='step':traces.setdefault(r['episode'],[]).append(r)
def ob(r):
 v=[]
 for k,j in [('agent',None),('ball','agent'),('goal','ball'),('velocity',None),('ballVelocity',None)]:v += [(r[k][axis]-(r[j][axis] if j else 0))/5 for axis in ['x','z']]
 return v
obs_errors=[];action_errors=[]
for i,ep in enumerate(eps):
 rs=traces[i];x=np.array([ob(r) for r in rs]);acts=np.array([[r['actionX'],r['actionZ']] for r in rs])
 for p in ep[:-1]:
  v=np.array(p.agent_info.observations[0].float_data.data);d=((x-v)**2).sum(axis=1);k=int(d.argmin());obs_errors.append(math.sqrt(d[k]));action_errors.append(float(np.max(np.abs(acts[k]-np.array(p.action_info.continuous_actions)))))
counts={'n':0,'beyond_demo_agentball_max':0,'beyond_demo_goal_max':0,'beyond_either':0,'within_both':0,'success_within_both':0,'success_beyond_either':0}
for folder in ['20261124-204809','20261124-204940']:
 for p in (Path('Diagnostics')/folder).glob('ActionBC15*.jsonl'):
  starts={}
  for l in p.open():
   r=json.loads(l)
   if r['kind']=='step':starts.setdefault(r['episode'],r);continue
   s=starts.pop(r['episode']);ab=math.hypot(s['agent']['x']-s['ball']['x'],s['agent']['z']-s['ball']['z']);bg=math.hypot(s['goal']['x']-s['ball']['x'],s['goal']['z']-s['ball']['z']);a=ab>2.325;b=bg>3.091;outside=a or b
   counts['n']+=1;counts['beyond_demo_agentball_max']+=a;counts['beyond_demo_goal_max']+=b;counts['beyond_either']+=outside;counts['within_both']+=not outside;counts['success_within_both']+=r['success'] and not outside;counts['success_beyond_either']+=r['success'] and outside
report={'recording_pair_alignment':{'n':len(obs_errors),'nearest_trace_obs_l2_quantiles':np.quantile(obs_errors,[0,.5,.9,.99,1]).tolist(),'nearest_trace_action_max_abs_error_quantiles':np.quantile(action_errors,[0,.5,.9,.99,1]).tolist(),'near_exact_action_fraction':float(np.mean(np.array(action_errors)<1e-5))},'coverage':counts}
(root/'data_quality.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
