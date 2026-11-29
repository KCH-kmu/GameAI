import json,math,collections,numpy as np
from pathlib import Path
from mlagents.trainers.demo_loader import load_demonstration
out=Path('Diagnostics/PushContinuity21');out.mkdir(exist_ok=True)
groups=collections.defaultdict(list);examples=[]
def process(model,obs,actions,key):
 x=np.asarray(obs);u=np.asarray(actions);a=x[:,:2]*5;b=a+x[:,2:4]*5;g=b+x[:,4:6]*5;av=x[:,6:8]*5;bv=x[:,8:10]*5
 d=g-b;d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-8);r=a-b;dist=np.linalg.norm(r,axis=1);cos=np.sum(-r*d,axis=1)/np.maximum(dist,1e-8);gate=(dist<1.5)&(cos>math.cos(math.radians(10)))
 moved=np.flatnonzero(np.linalg.norm(b-b[0],axis=1)>.1)
 if not len(moved):return
 start=moved[0];speed=np.linalg.norm(bv,axis=1);long=np.sum(u*d,axis=1);mask=np.arange(len(x))>=start;near=mask&(dist<1.5)
 sw=int(np.sum(gate[start+1:]!=gate[start:-1]));stops=int(np.sum((speed[start:-1]>.15)&(speed[start+1:]<=.15)))
 result={'key':key,'post_samples':int(mask.sum()),'mean_ball_speed':float(speed[mask].mean()),'p95_ball_speed':float(np.quantile(speed[mask],.95)),'near_ball_speed':float(speed[near].mean()) if near.any() else None,'post_slow_fraction':float((speed[mask]<.15).mean()),'near_brake_fraction':float((long[near]<-.05).mean()) if near.any() else None,'near_forward_action':float(long[near].mean()) if near.any() else None,'post_gate_switches':sw,'post_approach_fraction':float((~gate[mask]).mean()),'speed_drop_events':stops}
 groups[model].append(result)
for folder in ['20261125-042737','20261125-042856']:
 for f in Path('Diagnostics',folder).glob('*.jsonl'):
  if not f.name.startswith(('FailureRecovery12','Split20Gate10')):continue
  trace=[]
  for l in f.open():
   row=json.loads(l)
   if row['kind']=='step':trace.append(row)
   elif trace:
    # decision period5: compare at approximately the same sample frequency as demonstrations
    trace=trace[::5];obs=[];acts=[]
    for r in trace:
     obs.append([(r[k][a]-(r[j][a] if j else 0))/5 for k,j in [('agent',None),('ball','agent'),('goal','ball'),('velocity',None),('ballVelocity',None)] for a in ['x','z']]);acts.append([r['actionX'],r['actionZ']])
    process(row['model'],obs,acts,f'{folder}/{f.stem}/{row["episode"]}');trace=[]
for f in Path('TrainingData/AutoWeighted11').glob('Human*.demo'):
 _,pairs,_=load_demonstration(str(f));ep=[];i=0
 for p in pairs:
  ep.append(p)
  if p.agent_info.done:
   if len(ep)>3:process(f.stem,[list(p.agent_info.observations[0].float_data.data) for p in ep[:-2]],[list(p.action_info.continuous_actions) for p in ep[1:-1]],str(i))
   i+=1;ep=[]
summary={}
for m,es in groups.items():
 summary[m]={'episodes_with_ball_movement':len(es),**{k:float(np.mean([e[k] for e in es if e[k] is not None])) for k in es[0] if k not in ['key','post_samples']},'episodes_10plus_switches':sum(e['post_gate_switches']>=10 for e in es)}
examples=sorted(groups['Split20Gate10'],key=lambda e:e['post_gate_switches'],reverse=True)[:5]
report={'summary':summary,'examples':examples,'episodes':groups,'note':'Reconstructed stateless gate at period5 sampled observations. Human recorded trajectories are not paired starts; descriptive comparison only. All post-first0.1m ball movement.'}
(out/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({'summary':summary,'examples':examples[:2]},indent=2))
