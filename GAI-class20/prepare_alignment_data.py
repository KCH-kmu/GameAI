from pathlib import Path
import json, hashlib, math, statistics
from google.protobuf.internal.decoder import _DecodeVarint32
from mlagents_envs.communicator_objects.demonstration_meta_pb2 import DemonstrationMetaProto
from mlagents_envs.communicator_objects.brain_parameters_pb2 import BrainParametersProto
from mlagents.trainers.demo_loader import load_demonstration, write_demo

root=Path(__file__).resolve().parent
out=root/'TrainingData'/'Alignment02'
out.mkdir(parents=True,exist_ok=True)
report={}
for name in ['PushBallDemo','PushBallAlign']:
    src=root/'Assets'/'Demonstrations'/(name+'.demo')
    raw=src.read_bytes(); size,pos=_DecodeVarint32(raw,0)
    meta=DemonstrationMetaProto();meta.ParseFromString(raw[pos:pos+size])
    size,pos=_DecodeVarint32(raw,33)
    brain=BrainParametersProto();brain.ParseFromString(raw[pos:pos+size])
    spec,pairs,total=load_demonstration(str(src))
    kept=[];episode=[];rewards=[];rejected=0
    for pair in pairs:
        episode.append(pair)
        if pair.agent_info.done:
            obs=pair.agent_info.observations[0].float_data.data
            # Match the environment's actual goal radius, not reward sign alone.
            if not pair.agent_info.max_step_reached and math.hypot(obs[4]*5,obs[5]*5)<0.75 and pair.agent_info.reward>0:
                kept.extend(episode);rewards.append(sum(x.agent_info.reward for x in episode))
            else: rejected+=1
            episode=[]
    assert kept, 'No verified successful episodes'
    meta.number_steps=len(kept);meta.number_episodes=len(rewards);meta.mean_reward=statistics.mean(rewards)
    dest=out/(name+'Success.demo');write_demo(str(dest),meta,brain,kept)
    check,loaded,n=load_demonstration(str(dest))
    assert n==len(kept) and len(loaded)==len(kept) and check==spec
    report[name]={'source':str(src),'source_sha256':hashlib.sha256(raw).hexdigest(),'source_steps':total,'success_episodes':len(rewards),'rejected_completed':rejected,'incomplete_steps_excluded':len(episode),'training_steps':n,'destination':str(dest)}
(out/'manifest.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
