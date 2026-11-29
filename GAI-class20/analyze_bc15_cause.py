import json,math,statistics
from pathlib import Path
import numpy as np
import torch
from mlagents.trainers.demo_loader import load_demonstration,demo_to_buffer
from mlagents.trainers.torch_entities.networks import SimpleActor
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.buffer import BufferKey
out=Path('Diagnostics/ActionBC15CauseAudit');out.mkdir(exist_ok=True)
spec,pairs,_=load_demonstration('TrainingData/ActionBC15/CCWEmphasisActions.demo')
obs=np.array([p.agent_info.observations[0].float_data.data for p in pairs if not p.agent_info.done],dtype=np.float32)
actions=np.array([p.action_info.continuous_actions for p in pairs if not p.agent_info.done],dtype=np.float32)
initial=[];first=True
for p in pairs:
 if first:initial.append(list(p.agent_info.observations[0].float_data.data))
 first=p.agent_info.done
initial=np.array(initial)
raw_init=[];end_counts={};first_rows=[]
for folder in ['20261124-204809','20261124-204940']:
 for p in (Path('Diagnostics')/folder).glob('ActionBC15*.jsonl'):
  seen=set()
  for line in p.open():
   r=json.loads(line)
   if r['kind']=='step' and r['episode'] not in seen:
    seen.add(r['episode']);first_rows.append(r)
    v=[]
    for k,j in [('agent',None),('ball','agent'),('goal','ball'),('velocity',None),('ballVelocity',None)]:v += [(r[k][axis]-(r[j][axis] if j else 0))/5 for axis in ['x','z']]
    raw_init.append(v)
raw_init=np.array(raw_init,dtype=np.float32)
def metrics(x):
 ab=np.linalg.norm(x[:,2:4]*5,axis=1);bg=np.linalg.norm(x[:,4:6]*5,axis=1)
 return {'n':len(x),'agent_ball_distance_quantiles':np.quantile(ab,[0,.5,.9,1]).tolist(),'ball_goal_distance_quantiles':np.quantile(bg,[0,.5,.9,1]).tolist(),'agent_speed_quantiles':np.quantile(np.linalg.norm(x[:,6:8]*5,axis=1),[0,.5,.9,1]).tolist(),'max_abs_agent_coordinate':np.max(np.abs(x[:,:2]*5)).item()}
results={}
for name,path in [('baseline','Preserved/BeforeActionBC15/checkpoint.pt'),('bc','results/PushBall_GAIL_ActionBC15/PushBall/checkpoint.pt')]:
 a=SimpleActor(spec.observation_specs,NetworkSettings(normalize=True,hidden_units=128,num_layers=2),spec.action_spec)
 a.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['Policy']);a.eval()
 def predict(x):
  with torch.no_grad():
   enc,_=a.network_body([torch.tensor(x,dtype=torch.float32)])
   d=a.action_model._get_dists(enc,None).continuous
   mean=d.deterministic_sample().numpy()
   return mean,np.clip(mean,-3,3)/3
 mean,env=predict(obs);mi,ei=predict(raw_init)
 results[name]={'demo_raw_mean_MSE':float(np.mean((mean-actions)**2)),'demo_env_mean_MSE':float(np.mean((env-actions)**2)),'demo_env_mean_projection_on_expert':float(np.sum(env*actions)/np.sum(actions**2)),'demo_raw_mean_projection_on_expert':float(np.sum(mean*actions)/np.sum(actions**2)),'eval_initial_mean_env_action':ei.mean(axis=0).tolist(),'eval_initial_action_norm_quantiles':np.quantile(np.linalg.norm(ei,axis=1),[0,.5,.9,1]).tolist(),'clip_action':a.action_model.clip_action}
 np.savez(out/(name+'predictions.npz'),demo_raw=mean,demo_env=env,eval_initial=ei)
report={'demo_actions':{'n':len(actions),'norm_quantiles':np.quantile(np.linalg.norm(actions,axis=1),[0,.5,.9,.99,1]).tolist(),'zero_fraction':float(np.mean(np.linalg.norm(actions,axis=1)<1e-6))},'demo_all_coverage':metrics(obs),'demo_initial_coverage':metrics(initial),'eval_initial_coverage':metrics(raw_init),'predictions':results,'terminal_rows':sum(p.agent_info.done for p in pairs),'terminal_rows_not_last':sum(p.agent_info.done for p in pairs[:-1])}
(out/'offline.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
