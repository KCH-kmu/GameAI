"""Unity/Python deterministic rollout only. No trainer or optimizer updates."""
import json,time,hashlib
from pathlib import Path
import numpy as np,torch,onnx
from onnx.reference import ReferenceEvaluator
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents.trainers.settings import NetworkSettings
from bridge25 import BridgePolicy

torch.set_num_threads(2)
before=set(Path('Diagnostics').glob('20*'))
ch=EngineConfigurationChannel();ch.set_configuration_parameters(time_scale=20)
stats_channel=StatsSideChannel()
env=UnityEnvironment(file_name=None,base_port=5004,timeout_wait=300,side_channels=[ch,stats_channel])
report={'actual_optimizer_steps':0,'decisions':0,'terminal_resets':0,'max_action_error':0.,'memory_mismatch':0}
reference=ReferenceEvaluator(onnx.load('Assets/Models/Class20PushImprove23B_28.onnx'))
try:
 env.reset();name=next(iter(env.behavior_specs));policy=BridgePolicy(25,env.behavior_specs[name],NetworkSettings(normalize=False))
 policy.actor.deterministic_rollout=True
 weights={k:v.clone() for k,v in policy.actor.state_dict().items()};start=time.monotonic();ticks=0
 while time.monotonic()-start<600:
  ds,ts=env.get_steps(name)
  if len(ts):
   keys=['agent_0-'+str(int(i)) for i in ts.agent_id];policy.remove_memories(keys);report['terminal_resets']+=len(ts)
  if len(ds):
   keys=['agent_0-'+str(int(i)) for i in ds.agent_id]
   mem=policy.retrieve_memories(keys)[:,None,:]
   ai=policy.get_action(ds)
   ref=reference.run(['deterministic_continuous_actions','recurrent_out'],{'obs_0':ds.obs[0],'recurrent_in':mem})
   err=float(np.max(np.abs(ai.env_action.continuous-ref[0])))
   report['max_action_error']=max(report['max_action_error'],err)
   report['memory_mismatch']+=int(not np.array_equal(ai.outputs['memory_out'],ref[1][:,0,:]))
   assert err<2e-5 and report['memory_mismatch']==0
   report['decisions']+=len(ds);env.set_actions(name,ai.env_action)
  env.step();ticks+=1
  if ticks%100==0:
   stats_channel.stats.clear()
   folders=set(Path('Diagnostics').glob('20*'))-before
   for folder in folders:
    counts={}
    for f in folder.glob('*.jsonl'):
     for line in f.read_text().splitlines():
      try:r=json.loads(line)
      except json.JSONDecodeError:continue
      if r['kind']=='end':counts[r['model']]=counts.get(r['model'],0)+1
    if counts.get('Bridge25Live',0)>=256 and counts.get('PushImprove23B_28',0)>=256:
     report['folder']=folder.name;report['completed']=counts;break
   if 'completed' in report:break
 assert 'completed' in report,'Live rollout timed out before completion'
 report['weights_unchanged']=all(torch.equal(v,policy.actor.state_dict()[k]) for k,v in weights.items());assert report['weights_unchanged']
finally:
 env.close()
 Path('Diagnostics/Bridge25/live.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
