import json,math,collections,sys,numpy as np
from pathlib import Path
out=Path('Diagnostics/Bridge28Continuity');out.mkdir(exist_ok=True)
groups=collections.defaultdict(list);validation=[]
import torch
from export_hysteresis22 import HysteresisActor,ApproachNet,baseline
from split20_train import SplitActor
net=ApproachNet();net.load_state_dict(torch.load('Overnight20/approach20.pt',weights_only=False)['state']);base=baseline();torch.set_num_threads(4)
models={'Split20Gate10':SplitActor(net,base,10,1.5).eval(),'Hysteresis22_25':HysteresisActor(net,base,25).eval(),'Hysteresis22_30':HysteresisActor(net,base,30).eval()};counts=collections.Counter()
from train_push_improve23b import PushActor23
for name in ['PushImprove23B_24','PushImprove23B_28']:
 push=ApproachNet();push.load_state_dict(torch.load('TrainingData/PushImprove23B/'+name+'.pt',weights_only=False)['state']);models[name]=PushActor23(net,push).eval()
model26=PushActor23(ApproachNet(),ApproachNet()); state26=torch.load('results/PushBall_Bridge27_Pilot/PushBall/checkpoint.pt',weights_only=False)['Policy']; model26.load_state_dict({k[5:]:v for k,v in state26.items() if k.startswith('core.')}); models['Bridge27']=model26.eval()
model28=PushActor23(ApproachNet(),ApproachNet()); state28=torch.load('results/PushBall_Bridge28_Million/PushBall/checkpoint.pt',weights_only=False)['Policy']; model28.load_state_dict({k[5:]:v for k,v in state28.items() if k.startswith('core.')}); models['Bridge28']=model28.eval()
for folder in sys.argv[1:]:
 for f in Path('Diagnostics',folder).glob('*.jsonl'):
  trace=[]
  for line in f.open():
   row=json.loads(line)
   if row['kind']=='step':trace.append(row);continue
   if not trace:continue
   rs=trace;trace=[];model=row['model'];x=np.array([[(r[k][a]-(r[j][a] if j else 0))/5 for k,j in [('agent',None),('ball','agent'),('goal','ball'),('velocity',None),('ballVelocity',None)] for a in ['x','z']] for r in rs],dtype=np.float32);u=np.array([[r['actionX'],r['actionZ']] for r in rs]);a=x[:,:2]*5;b=a+x[:,2:4]*5;g=b+x[:,4:6]*5;bv=x[:,8:10]*5;d=g-b;d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-8);rel=a-b;dist=np.linalg.norm(rel,axis=1);cos=np.sum(-rel*d,axis=1)/np.maximum(dist,1e-8)
   prior=False;mem=[];gate=[];decision=np.r_[True,np.any(np.abs(np.diff(u,axis=0))>1e-8,axis=1)]
   threshold=math.cos(math.radians(25))
   for di,r,c in zip(decision,dist,cos):
    mem.append(float(prior));enter=r<1.5 and c>math.cos(math.radians(10));prior=(bool(enter or (prior and c>threshold)) if model!='Split20Gate10' else bool(enter)) if di else prior;gate.append(prior)
   gate=np.array(gate)
   if counts[model]<3:
    with torch.no_grad():pred=models[model](torch.tensor(x),torch.tensor(mem).reshape(-1,1,1))[2].numpy() if model!='Split20Gate10' else models[model](torch.tensor(x))[2].numpy()
    valid_decision=decision.copy();valid_decision[0]=False;err=float(np.max(np.abs(pred[valid_decision]-u[valid_decision])));validation.append({'model':model,'episode':row['episode'],'max_action_replay_error':err,'bad_indices':np.flatnonzero(valid_decision & (np.max(np.abs(pred-u),axis=1)>1e-4)).tolist()[:30]});counts[model]+=1
   moved=np.flatnonzero(np.linalg.norm(b-b[0],axis=1)>.1)
   if not len(moved):groups[model].append({'success':row['success'],'ball_moved':False});continue
   start=moved[0];speed=np.linalg.norm(bv,axis=1);near=dist[start:]<1.5;long=np.sum(u*d,axis=1);sw=int(np.sum(gate[start+1:]!=gate[start:-1]));slow=speed[start:]<.15
   groups[model].append({'success':row['success'],'ball_moved':True,'mean_ball_speed':float(speed[start:].mean()),'slow_fraction':float(slow.mean()),'near_brake_fraction':float((long[start:][near]<-.05).mean()) if near.any() else None,'switches':sw,'speed_drop_events':int(np.sum((speed[start:-1]>.15)&(speed[start+1:]<=.15))),'no_slow_samples':not bool(slow.any())})
summary={}
for m,es in groups.items():
 moved=[e for e in es if e['ball_moved']];summary[m]={'episodes':len(es),'moved':len(moved),'never_moved':len(es)-len(moved),**{k:float(np.mean([e[k] for e in moved if e[k] is not None])) for k in ['mean_ball_speed','slow_fraction','near_brake_fraction','switches','speed_drop_events']},'episodes_10plus_switches':sum(e['switches']>=10 for e in moved),'episodes_no_slow_samples':sum(e['no_slow_samples'] for e in moved)}
report={'folders':sys.argv[1:],'summary':summary,'action_replay_validation':validation,'episodes':groups,'definition':'At all physics samples; state updates reconstructed when action changes, after first ball displacement>0.1; episode means; slow<0.15; switches reconstructed with reset state each episode and validated against real actions at inferred decision rows. Identical consecutive action decisions are not detected.'};(out/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({'summary':summary,'action_replay_validation':validation},indent=2))
