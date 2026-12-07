"""Training-only sampling of aligned turns, recovery states, and spawn 6."""
import re
from pathlib import Path
import numpy as np
from mlagents.trainers.demo_loader import get_demo_files
from mlagents.trainers.buffer import AgentBuffer, BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeAlignedDemonstrations import aligned_demo_to_buffer

def critical_weights(observations, actions, spawn_six=False):
    velocity=observations[:,4:6]
    speed=np.linalg.norm(velocity,axis=1)
    command=np.linalg.norm(actions,axis=1)
    cosine=(velocity*actions).sum(1)/(speed*command+1e-8)
    turns=(speed>0.1)&(command>0.1)&(cosine<0.866)
    recovery=(speed<0.05)&(command>0.2)
    near_turn=turns.copy()
    for offset in range(1,4):
        near_turn[offset:] |= turns[:-offset]
        near_turn[:-offset] |= turns[offset:]
    weights=np.ones(len(actions),dtype=int)
    weights[near_turn]=8
    weights[recovery]=np.maximum(weights[recovery],6)
    if spawn_six:weights*=3
    return weights

def bottleneck_weights(observations, base_weights, recovery_file=False):
    weights=base_weights.copy()
    if recovery_file: weights=np.maximum(weights,12)
    x=observations[:,2]*30;z=observations[:,3]*30
    critical=(x>-11)&(x<-4)&(z>-8)&(z<-3)
    weights[critical]=np.maximum(weights[critical],24)
    return weights

def edge_weights(observations,base_weights,name):
    weights=base_weights.copy()
    if name.startswith('Ret'): weights=np.maximum(weights,6)
    if name.startswith('Edge'): weights=np.maximum(weights,12)
    x=observations[:,2]*30;z=observations[:,3]*30
    early=(x>23)&(z>-15)&(z<2)
    weights[early]=np.maximum(weights[early],48)
    return weights

def balanced_demo_to_buffer(path,sequence_length,expected_behavior_spec=None,target_bottleneck=False,target_edge=False):
    if sequence_length!=1:
        raise ValueError('Balanced row sampling is only valid for this non-recurrent policy')
    result=AgentBuffer()
    for file in get_demo_files(path):
        spec,buf=aligned_demo_to_buffer(file,1,expected_behavior_spec)
        name=Path(file).stem
        match=re.search(r'S(\d+)',name)
        spawn_six=int(match.group(1))==6 if match else name.startswith('Recovery') and int(name[-2:])%8==5
        obs=np.asarray(buf[ObsUtil.get_name_at(1)])
        actions=np.asarray(buf[BufferKey.CONTINUOUS_ACTION])
        weights=critical_weights(obs,actions,spawn_six)
        if target_bottleneck:
            weights=bottleneck_weights(obs,weights,name.startswith('Bott'))
        if target_edge:
            weights=edge_weights(obs,weights,name)
        indices=np.repeat(np.arange(len(actions)),weights)
        for key,values in buf.items():
            result[key].extend(np.asarray(values)[indices])
    return spec,result

def bottleneck_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    return balanced_demo_to_buffer(path,sequence_length,expected_behavior_spec,True)

def edge_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    return balanced_demo_to_buffer(path,sequence_length,expected_behavior_spec,True,True)
