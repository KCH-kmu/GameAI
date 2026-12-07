"""Fresh physical first-entry prefixes; BC only, never fabricated PPO returns."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil

ROOT=Path('Diagnostics/EntranceDemo10k')
SPAWN='entrance_spawn'
PHASE='entrance_phase'

def prepare():
    starts=np.array([[-25,-25],[0,-25],[25,-25],[25,25],[0,25],[-25,25],[-25,5],[25,-5]])
    packed={k:[] for k in ['rays','vec','actions','spawns','phases']}
    validation={k:[] for k in packed};seen=set();manifest=[];duplicates=0
    files=sorted((ROOT/'recordings').glob('*.json'))
    if len(files)!=32:raise ValueError('Expected all 32 fresh recording outcomes')
    for file in files:
        r=json.loads(file.read_text());rows=r['rows'];s=int(r['spawn'])
        if r['outcome']!='StageEntry' or r['highest_stage']!=1 or abs(r['stage_reward']-.1)>1e-5:
            raise ValueError('Unsuccessful first-entry recording: '+str(file))
        rays=np.asarray([x['observations'][0] for x in rows],np.float32)
        vec=np.asarray([x['observations'][1] for x in rows],np.float32)
        actions=np.asarray([x['action'] for x in rows],np.float32)
        positions=np.asarray([x['position'] for x in rows],np.float32)[:,[0,2]]
        if rays.shape[1:]!=(250,) or vec.shape[1:]!=(14,) or actions.shape[1:]!=(2,):raise ValueError('Sensor/action schema mismatch')
        if np.linalg.norm(positions[0]-starts[s-1])>.2:raise ValueError('Not an original spawn')
        if np.max(np.abs(vec[:,2:4]*30-positions))>.001:raise ValueError('Position/observation alignment mismatch')
        if not np.isfinite(np.concatenate([rays,vec,actions],axis=1)).all() or np.abs(actions).max()>1:raise ValueError('Invalid data')
        end=np.array(r['end_position'])[[0,2]]
        if not (abs(end[0])<10.85 and abs(end[1])<9.35):raise ValueError('Entry not inside middle boundary')
        corners=np.r_[False,np.linalg.norm(np.diff(actions,axis=0),axis=1)>.06]
        # Include approach to turns, not just the single abrupt action change.
        corners=np.convolve(corners.astype(int),np.ones(7,int),mode='same')>0
        phases=np.where(np.arange(len(rows))>=len(rows)-20,2,np.where(corners,1,0))
        added=0;destination=validation if r['variant']==3 else packed
        for i in range(len(rows)):
            digest=hashlib.sha256(rays[i].tobytes()+vec[i].tobytes()+actions[i].tobytes()).hexdigest()
            if digest in seen:duplicates+=1;continue
            seen.add(digest);added+=1
            for k,v in [('rays',rays[i]),('vec',vec[i]),('actions',actions[i]),('spawns',s),('phases',phases[i])]:destination[k].append(v)
        manifest.append(dict(file=str(file),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),spawn=s,variant=r['variant'],partition='validation' if r['variant']==3 else 'training',rows=len(rows),unique_rows=added,seconds=r['seconds']))
    np.savez_compressed(ROOT/'prefixes.npz',**{k:np.asarray(v) for k,v in packed.items()})
    np.savez_compressed(ROOT/'validation-prefixes.npz',**{k:np.asarray(v) for k,v in validation.items()})
    report=dict(recordings=32,successful_entries=32,unique_rows=len(seen),duplicate_rows_removed=duplicates,
        training_rows=len(packed['actions']),validation_rows=len(validation['actions']),training_recordings=24,validation_recordings=8,
        per_start={str(s):sum(x==s for x in packed['spawns']) for s in range(1,9)},files=manifest,
        goal_demonstrations=False,terminal_goals_fabricated=0,ppo_transitions_from_demos=0,
        alignment='Direct observation[t] and teacher action[t]; no .demo shift',
        held_out_or_final_states_used=False,npz_sha256=hashlib.sha256((ROOT/'prefixes.npz').read_bytes()).hexdigest())
    (ROOT/'data-audit.json').write_text(json.dumps(report,indent=2));return report

def load_prefixes(path,sequence_length,expected_behavior_spec=None):
    if sequence_length!=1 or expected_behavior_spec is None:raise ValueError('Explicit feed-forward behavior spec required')
    spec=expected_behavior_spec
    if [tuple(x.shape) for x in spec.observation_specs]!=[(250,),(14,)] or spec.action_spec.continuous_size!=2:raise ValueError('Wrong behavior')
    audit=json.loads((ROOT/'data-audit.json').read_text())
    if hashlib.sha256((ROOT/'prefixes.npz').read_bytes()).hexdigest()!=audit['npz_sha256']:raise ValueError('Stale prefix data')
    a=np.load(ROOT/'prefixes.npz');n=len(a['actions']);b=AgentBuffer()
    for k,v in {ObsUtil.get_name_at(0):a['rays'],ObsUtil.get_name_at(1):a['vec'],BufferKey.CONTINUOUS_ACTION:a['actions'],
        BufferKey.PREV_ACTION:np.empty((n,0),np.float32),BufferKey.DONE:np.zeros(n,bool),BufferKey.ENVIRONMENT_REWARDS:np.zeros(n,np.float32),
        SPAWN:a['spawns'],PHASE:a['phases']}.items():b[k].extend(v)
    return spec,b

def balanced_indices(spawns,phases,rng):
    result=[]
    for s in range(1,9):
        pool=np.flatnonzero(spawns==s)
        if len(pool)<32:raise ValueError('Missing start coverage')
        selected=[]
        for phase,count in [(1,8),(2,8)]:
            choices=pool[(phases[pool]==phase)&~np.isin(pool,selected)]
            selected.extend(rng.choice(choices,min(count,len(choices)),replace=False).tolist())
        choices=pool[~np.isin(pool,selected)]
        selected.extend(rng.choice(choices,32-len(selected),replace=False).tolist());result.extend(selected)
    return np.asarray(result)

def entrance_bc_update(self):
    if not hasattr(self,'entrance_calls'):self.entrance_calls=0
    b=self.demonstration_buffer;spawns=np.asarray(b[SPAWN]);phases=np.asarray(b[PHASE])
    rng=np.random.default_rng(9700+self.entrance_calls);losses=[]
    from MazeProtectedRecovery import mean_action
    for _ in range(64):
        ix=balanced_indices(spawns,phases,rng)
        obs=[torch.as_tensor(np.asarray(b[ObsUtil.get_name_at(i)])[ix],dtype=torch.float32) for i in range(2)]
        target=torch.as_tensor(np.asarray(b[BufferKey.CONTINUOUS_ACTION])[ix],dtype=torch.float32)
        prediction=mean_action(self.policy.actor,obs)
        loss=(prediction-target).square().mean()
        self.optimizer.zero_grad();loss.backward();self.optimizer.step();losses.append(float(loss.detach()))
    self.entrance_calls+=1;self.has_updated=True
    record=dict(call=self.entrance_calls,environment_step=int(self.policy.get_current_step()),minibatches=64,examples=64*256,first_loss=losses[0],last_loss=losses[-1],mean_loss=float(np.mean(losses)))
    with (ROOT/'bc-updates.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    return {'Losses/Entrance BC':float(np.mean(losses)),'Entrance/BC Calls':float(self.entrance_calls)}
