"""Training-only late-corner recovery, latest-policy retention, and floor quotas."""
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
KINDS={'retain':0,'expert':1,'repair':2,'floor':3,'late':4,'orbit':5}
def orbit_quotas(spawn):
    if spawn==1:return [('retain',4096),('late',4096),('orbit',4096)]
    if spawn==3:return [('retain',4096),('expert',2048),('late',6144)]
    if spawn==8:return [('retain',4096),('floor',2048),('repair',3072),('orbit',3072)]
    if spawn in (2,4):return [('retain',4096),('expert',2048),('repair',2048),('orbit',4096)]
    if spawn in (2,4,6):return [('retain',4096),('expert',4096),('repair',4096)]
    return [('retain',6144),('expert',6144)]
def legacy_orbit_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    if sequence_length!=1:raise ValueError('Junction sampling requires feed-forward policy')
    pools={s:{k:[] for k in KINDS} for s in range(1,9)}
    for file in sorted(get_demo_files(path)):
        spec,b=aligned_demo_to_buffer(file,1,expected_behavior_spec)
        name=Path(file).stem;match=re.search(r'S(\d+)',name)
        spawn=int(match.group(1)) if match else int(name[-2:])%8+1
        kind='orbit' if name.startswith('Orbit') else 'retain' if name.startswith('Keep') else 'late' if name.startswith('Late') else 'repair' if name.startswith('Junc') else 'floor' if name.startswith('FloorS08C') else 'expert'
        o=np.asarray(b[ObsUtil.get_name_at(1)]);a=np.asarray(b[BufferKey.CONTINUOUS_ACTION])
        w=bottleneck_weights(o,critical_weights(o,a),name.startswith('Bott'))
        shared=(o[:,2]*30>23)&(o[:,3]*30>-15)&(o[:,3]*30<-8)
        w[shared]=np.maximum(w[shared],16)
        w=floor_weights(o,w)
        if kind=='repair':w[:30]=np.maximum(w[:30],64)
        if kind=='late':w[:30]=np.maximum(w[:30],96)
        if kind=='orbit':w[:40]=np.maximum(w[:40],96)
        pools[spawn][kind].append((b,w))
    rng=np.random.default_rng(41);result=AgentBuffer()
    for spawn in range(1,9):
        for kind,count in orbit_quotas(spawn):
            chunks=pools[spawn][kind]
            if not chunks:raise ValueError(f'Missing {kind} demonstrations for {spawn}')
            w=np.concatenate([w for _,w in chunks]).astype(float)
            selected=rng.choice(len(w),size=count,replace=True,p=w/w.sum())
            for key in chunks[0][0].keys():result[key].extend(np.concatenate([np.asarray(b[key]) for b,_ in chunks])[selected])
            result[PRESERVE_KEY].extend(np.full(count,kind=='retain',dtype=np.float32))
            result[SPAWN_KEY].extend(np.full(count,spawn,dtype=np.int32))
            result[KIND_KEY].extend(np.full(count,KINDS[kind],dtype=np.int32))
    return spec,result

def orbit_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    """Prepared unique replay; the legacy implementation remains for audit reproducibility."""
    from MazePreparedDemonstrations import prepared_demo_to_buffer
    return prepared_demo_to_buffer(path,sequence_length,expected_behavior_spec)
