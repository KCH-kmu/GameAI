"""Training-only quotas for on-policy oscillation recovery and floor retention."""
import re
from pathlib import Path
import numpy as np
from mlagents.trainers.demo_loader import get_demo_files
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeAlignedDemonstrations import aligned_demo_to_buffer
from MazeBalancedDemonstrations import critical_weights,bottleneck_weights
from MazeSharedDemonstrations import floor_weights,PRESERVE_KEY,SPAWN_KEY
KIND_KEY='maze_bc_kind'
KINDS={'retain':0,'expert':1,'repair':2,'floor':3}
def junction_quotas(spawn):
    if spawn==8:return [('expert',2048),('floor',2048),('repair',8192)]
    if spawn in (2,4,6):return [('retain',4096),('expert',4096),('repair',4096)]
    return [('retain',6144),('expert',6144)]
def junction_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    if sequence_length!=1:raise ValueError('Junction sampling requires feed-forward policy')
    pools={s:{k:[] for k in KINDS} for s in range(1,9)}
    for file in sorted(get_demo_files(path)):
        spec,b=aligned_demo_to_buffer(file,1,expected_behavior_spec)
        name=Path(file).stem;match=re.search(r'S(\d+)',name)
        spawn=int(match.group(1)) if match else int(name[-2:])%8+1
        kind='retain' if name.startswith('Ret') else 'repair' if name.startswith('Junc') else 'floor' if name.startswith('FloorS08C') else 'expert'
        o=np.asarray(b[ObsUtil.get_name_at(1)]);a=np.asarray(b[BufferKey.CONTINUOUS_ACTION])
        w=bottleneck_weights(o,critical_weights(o,a),name.startswith('Bott'))
        shared=(o[:,2]*30>23)&(o[:,3]*30>-15)&(o[:,3]*30<-8)
        w[shared]=np.maximum(w[shared],16)
        w=floor_weights(o,w)
        if kind=='repair':w[:30]=np.maximum(w[:30],64)
        pools[spawn][kind].append((b,w))
    rng=np.random.default_rng(37);result=AgentBuffer()
    for spawn in range(1,9):
        for kind,count in junction_quotas(spawn):
            chunks=pools[spawn][kind]
            if not chunks:raise ValueError(f'Missing {kind} demonstrations for {spawn}')
            w=np.concatenate([w for _,w in chunks]).astype(float)
            selected=rng.choice(len(w),size=count,replace=True,p=w/w.sum())
            for key in chunks[0][0].keys():result[key].extend(np.concatenate([np.asarray(b[key]) for b,_ in chunks])[selected])
            result[PRESERVE_KEY].extend(np.full(count,kind=='retain',dtype=np.float32))
            result[SPAWN_KEY].extend(np.full(count,spawn,dtype=np.int32))
            result[KIND_KEY].extend(np.full(count,KINDS[kind],dtype=np.int32))
    return spec,result
