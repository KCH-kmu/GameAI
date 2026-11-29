from pathlib import Path
import json,hashlib,math,statistics,shutil
from google.protobuf.internal.decoder import _DecodeVarint32
from mlagents_envs.communicator_objects.demonstration_meta_pb2 import DemonstrationMetaProto
from mlagents_envs.communicator_objects.brain_parameters_pb2 import BrainParametersProto
from mlagents.trainers.demo_loader import load_demonstration,write_demo,demo_to_buffer
src=Path('TrainingData/SyntheticRoute09/SyntheticRoute09Validated.demo');raw=src.read_bytes();n,pos=_DecodeVarint32(raw,0);meta=DemonstrationMetaProto();meta.ParseFromString(raw[pos:pos+n]);n,pos=_DecodeVarint32(raw,33);brain=BrainParametersProto();brain.ParseFromString(raw[pos:pos+n]);spec,pairs,total=load_demonstration(str(src))
eps=[];ep=[]
for p in pairs:
 ep.append(p)
 if p.agent_info.done:eps.append(ep);ep=[]
assert len(eps)==30 and not ep
ccw=[];cw=[];angles=[]
for ep in eps:
 o=ep[0].agent_info.observations[0].float_data.data;a=(-o[2],-o[3]);b=(-o[4],-o[5]);angle=math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1]));angles.append(angle)
 (ccw if angle>0 else cw).append(ep)
 for p in ep[:-1]:
  acts=p.action_info.continuous_actions
  assert len(acts)==2 and all(math.isfinite(x) and abs(x)<=1.001 for x in acts)
assert len(ccw)==len(cw)==15
out=Path('TrainingData/ActionBC15');out.mkdir(exist_ok=False)
# Keep complete recorded episodes and their original observation/action pairing.
selected=ccw+ccw+cw
kept=[p for ep in selected for p in ep];meta.number_steps=len(kept);meta.number_episodes=len(selected);meta.mean_reward=statistics.mean(sum(p.agent_info.reward for p in ep) for ep in selected)
dest=out/'CCWEmphasisActions.demo';write_demo(str(dest),meta,brain,kept);s2,p2,n2=load_demonstration(str(dest));assert s2==spec and n2==len(kept)
_,buf=demo_to_buffer(str(dest),1,spec)
manifest=dict(source_type='SCRIPTED_SYNTHETIC_EXPERT_NOT_HUMAN',source=str(src),source_sha256=hashlib.sha256(raw).hexdigest(),unique_ccw_episodes=15,unique_cw_episodes=15,effective_ccw_episodes=30,effective_cw_episodes=15,ccw_steps=sum(map(len,ccw))*2,cw_steps=sum(map(len,cw)),steps=len(kept),bc_buffer_experiences=buf.num_experiences,initial_signed_angles=angles,output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),method='Complete CCW episodes duplicated intentionally2x; CW support retained1x. Original actions and observations unmodified. Not45unique demonstrations.')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
p=Path('Preserved/BeforeActionBC15');p.mkdir(exist_ok=False)
for s,n in [('results/PushBall_GAIL_FailureRecovery12/PushBall/checkpoint.pt','checkpoint.pt'),('Assets/Models/Class20FailureRecovery12.onnx','PushBall.onnx'),('config/pushball_gail_ccw14.yaml','previous_configuration.yaml'),('Assets/Scripts/PushBallAgent.cs','PushBallAgent.cs')]:shutil.copy2(s,p/n)
(p/'hashes.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir()},indent=2))
s=Path('config/pushball_gail_ccw14.yaml').read_text().replace('Preserved/BeforeCCW14/checkpoint.pt','Preserved/BeforeActionBC15/checkpoint.pt').replace('    max_steps: 1000000','    behavioral_cloning:\n      demo_path: TrainingData/ActionBC15/CCWEmphasisActions.demo\n      strength: 1.0\n      steps: 0\n      batch_size: 256\n      num_epoch: 3\n      samples_per_update: 0\n    max_steps: 1000000')
Path('config/pushball_gail_actionbc15.yaml').write_text(s)
print(json.dumps(manifest,indent=2))
