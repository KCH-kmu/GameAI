"""Project-local BC adapter. Original .demo and installed SDK remain untouched.
Only feed-forward, one vector observation, two continuous actions supported.
NPZ labels are ENVIRONMENT actions; the loss maps them to internal Gaussian units.
"""
import json, hashlib
from pathlib import Path
import numpy as np
import torch
from mlagents.trainers.demo_loader import load_demonstration
from mlagents.trainers.buffer import AgentBuffer, BufferKey
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.agent_action import AgentAction


def prepare(source, destination, ccw_copies=2):
    source, destination = Path(source), Path(destination)
    if destination.exists(): raise FileExistsError(destination)
    spec, pairs, _ = load_demonstration(str(source))
    assert spec.action_spec.continuous_size == 2 and spec.action_spec.discrete_size == 0
    episodes, current = [], []
    for pair in pairs:
        current.append(pair)
        if pair.agent_info.done: episodes.append(current); current=[]
    obs, act, ids, indices = [], [], [], []
    unique_count=0
    for episode_id, ep in enumerate(episodes):
        first=np.asarray(ep[0].agent_info.observations[0].float_data.data)
        offset=-first[2:4]; behind=-first[4:6]
        ccw=offset[0]*behind[1]-offset[1]*behind[0] > 0
        # Exclude terminal rows AND last decision (next row terminal label unverified).
        for j in range(len(ep)-2):
            x=np.asarray(ep[j].agent_info.observations[0].float_data.data,dtype=np.float32)
            y=np.asarray(ep[j+1].action_info.continuous_actions,dtype=np.float32)
            assert x.shape==(10,) and y.shape==(2,)
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.max(np.abs(y))<=1
            unique_count+=1
            for _ in range(ccw_copies if ccw else 1):
                obs.append(x);act.append(y);ids.append(episode_id);indices.append(j)
    destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez(destination,observations=np.array(obs),environment_actions=np.array(act),episode_ids=np.array(ids),record_indices=np.array(indices))
    manifest=dict(format='bc-environment-actions-v1',source=str(source.resolve()),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_type='SCRIPTED_SYNTHETIC_EXPERT',complete_episodes=len(episodes),unique_pairs=unique_count,weighted_pairs=len(obs),ccw_copies=ccw_copies,discarded_incomplete_records=len(current),excluded_terminal_rows=len(episodes),excluded_last_decision_rows=len(episodes),npz_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
    return manifest


def corrected_buffer(path, sequence_length, expected_behavior_spec=None):
    if sequence_length != 1: raise ValueError('Only non-recurrent BC supported')
    path=Path(path)
    if path.suffix!='.npz': raise ValueError('Corrected BC requires audited NPZ, not raw .demo')
    meta=json.loads(path.with_suffix('.json').read_text())
    if meta['format']!='bc-environment-actions-v1': raise ValueError('Wrong format')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['npz_sha256']: raise ValueError('Dataset changed')
    spec,_,_=load_demonstration(meta['source'])
    if hashlib.sha256(Path(meta['source']).read_bytes()).hexdigest()!=meta['source_sha256']: raise ValueError('Source changed')
    if expected_behavior_spec is not None and spec!=expected_behavior_spec: raise ValueError('Behavior mismatch')
    data=np.load(path,allow_pickle=False);buff=AgentBuffer()
    for x,y in zip(data['observations'],data['environment_actions']):
        buff[ObsUtil.get_name_at(0)].append(x)
        buff[BufferKey.CONTINUOUS_ACTION].append(y)
    return spec,buff


def internal_targets(environment_actions, clip_action):
    # PPO executes clamp(raw,-3,3)/3. Raw target3u has exactly the desired execution u.
    # Compare in internal space to retain gradient even when raw prediction is saturated.
    return environment_actions * (3.0 if clip_action else 1.0)


def corrected_loss(self, selected_actions, log_probs, expert_actions):
    if self.policy.behavior_spec.action_spec.discrete_size: raise ValueError('Discrete BC not supported')
    target=internal_targets(expert_actions.continuous_tensor,self.policy.actor.action_model.clip_action)
    return torch.nn.functional.mse_loss(selected_actions.continuous_tensor,target)


def install():
    # Process-local BC module hooks only. GAIL loader and SDK files unchanged.
    import mlagents.trainers.torch_entities.components.bc.module as bc
    bc.demo_to_buffer=corrected_buffer
    bc.BCModule._behavioral_cloning_loss=corrected_loss
