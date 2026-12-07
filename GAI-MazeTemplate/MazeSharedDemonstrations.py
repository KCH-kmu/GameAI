"""BC-only source metadata and equal spawn quotas; never extra observations."""
import re
from pathlib import Path
import numpy as np
from mlagents.trainers.demo_loader import get_demo_files
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeAlignedDemonstrations import aligned_demo_to_buffer
from MazeBalancedDemonstrations import critical_weights

# AgentBuffer permits auxiliary fields in training; these are only consumed by BC.
PRESERVE_KEY='maze_bc_preserve'
SPAWN_KEY='maze_bc_source_spawn'

def floor_weights(observations,weights):
    # Include approach and return context around a real missing-floor observation.
    # This changes only demonstration sampling, never deployed actions.
    danger=np.any(observations[:,6:14]<0.5,axis=1)
    context=danger.copy()
    for offset in range(1,6):
        context[offset:] |= danger[:-offset]
        context[:-offset] |= danger[offset:]
    result=weights.copy()
    result[context]=np.maximum(result[context],48)
    return result

def shared_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    if sequence_length!=1:raise ValueError('Source balancing requires non-recurrent BC')
    pools={s:{'retain':[],'expert':[]} for s in range(1,9)}
    spec=None
    for file in sorted(get_demo_files(path)):
        spec,b=aligned_demo_to_buffer(file,1,expected_behavior_spec)
        name=Path(file).stem;match=re.search(r'S(\d+)',name)
        spawn=int(match.group(1)) if match else int(name[-2:])%8+1
        kind='retain' if name.startswith('Ret') else 'expert'
        obs=np.asarray(b[ObsUtil.get_name_at(1)]);actions=np.asarray(b[BufferKey.CONTINUOUS_ACTION])
        w=critical_weights(obs,actions)
        x=obs[:,2]*30;z=obs[:,3]*30
        shared=(x>23)&(z>-15)&(z<-8)
        w[shared]=np.maximum(w[shared],16)
        w=floor_weights(obs,w)
        pools[spawn][kind].append((b,w))
    rng=np.random.default_rng(29);result=AgentBuffer()
    for spawn in range(1,9):
        quotas=[('retain',4096),('expert',4096)] if spawn<8 else [('expert',8192)]
        for kind,count in quotas:
            chunks=pools[spawn][kind]
            if not chunks:raise ValueError(f'Missing {kind} source for spawn {spawn}')
            weights=np.concatenate([w for _,w in chunks]).astype(float)
            selected=rng.choice(len(weights),size=count,replace=True,p=weights/weights.sum())
            for key in chunks[0][0].keys():
                values=np.concatenate([np.asarray(b[key]) for b,_ in chunks])
                result[key].extend(values[selected])
            result[PRESERVE_KEY].extend(np.full(count,kind=='retain',dtype=np.float32))
            result[SPAWN_KEY].extend(np.full(count,spawn,dtype=np.int32))
    return spec,result
