from pathlib import Path
import json,hashlib,math,statistics
from google.protobuf.internal.decoder import _DecodeVarint32
from mlagents_envs.communicator_objects.demonstration_meta_pb2 import DemonstrationMetaProto
from mlagents_envs.communicator_objects.brain_parameters_pb2 import BrainParametersProto
from mlagents.trainers.demo_loader import load_demonstration,write_demo
p=Path('TrainingData/SyntheticRoute09');src=p/'raw/SyntheticRoute09.demo';raw=src.read_bytes()
n,pos=_DecodeVarint32(raw,0);meta=DemonstrationMetaProto();meta.ParseFromString(raw[pos:pos+n]);n,pos=_DecodeVarint32(raw,33);brain=BrainParametersProto();brain.ParseFromString(raw[pos:pos+n])
spec,pairs,total=load_demonstration(str(src));episode=[];kept=[];rewards=[];counts=[]
for pair in pairs:
 episode.append(pair)
 if pair.agent_info.done:
  obs=pair.agent_info.observations[0].float_data.data
  assert not pair.agent_info.max_step_reached and math.hypot(obs[4]*5,obs[5]*5)<.75 and pair.agent_info.reward>0
  counts.append(len(episode));rewards.append(sum(x.agent_info.reward for x in episode));kept.extend(episode);episode=[]
assert len(counts)==30
metrics=json.loads(Path('Diagnostics/20261124-172728/rules-evaluation.json').read_text())['summary']['SyntheticRoute09'];assert metrics['success']==30 and metrics['aligned_before_moving']==30
routes=json.loads(Path('Diagnostics/20261124-172728/route-evaluation.json').read_text())['summary']['SyntheticRoute09'];assert routes['large_wrong_way_episodes']==0
meta.number_steps=len(kept);meta.number_episodes=30;meta.mean_reward=statistics.mean(rewards)
out=p/'SyntheticRoute09Validated.demo';write_demo(str(out),meta,brain,kept);s2,k2,n2=load_demonstration(str(out));assert s2==spec and n2==len(kept)
old=json.loads(Path('Preserved/BeforeAutoDemo/hashes.json').read_text());assert all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==v for n,v in old.items())
manifest={'source_type':'SYNTHETIC_SCRIPTED_EXPERT_NOT_HUMAN_NOT_LEARNED_POLICY','source':str(src),'source_sha256':hashlib.sha256(raw).hexdigest(),'validated_file':str(out),'validated_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'episodes':30,'steps':len(kept),'incomplete_steps_removed':len(episode),'episode_steps':counts,'seed':73019,'offsets_degrees':[30,-30,60,-60,90,-90,120,-120,150,-150]*3,'diagnostics':'Diagnostics/20261124-172728','metrics':metrics,'route_metrics':routes,'human_demos_and_models_hashes_unchanged':True,'controller_sha256':hashlib.sha256(Path('Assets/Scripts/Class20AutoDemo.cs').read_bytes()).hexdigest(),'observations':str(spec.observation_specs),'actions':str(spec.action_spec),'training_started':False}
(p/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
