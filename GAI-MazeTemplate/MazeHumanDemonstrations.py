"""Validated human TRAIN successes only. No test/holdout/synthetic/failure samples."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
ROOT=Path('Diagnostics/HumanPilot');RUN_ROOT=ROOT/'round1'
def prepare():
    from Diagnostics.validate_human_recordings import validate
    ROOT.mkdir(parents=True,exist_ok=True);data={k:[] for k in ['rays','vec','actions','spawns','takes','phases']};manifest=[];excluded=[];counts={s:0 for s in range(1,9)}
    for p in sorted(Path('Demonstrations/HumanMemory/training').glob('*.summary.json')):
        r=validate(p)
        if not r['training_eligible']:excluded.append(r);continue
        s=r['spawn'];counts[s]+=1;take=len(manifest)
        raw=json.loads(p.read_text(encoding='utf-8'));path=p.parent/raw['frames_file'];rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()][1:-1]
        actions=np.asarray([x['action'] for x in rows]);turn=np.r_[False,np.linalg.norm(np.diff(actions,axis=0),axis=1)>.15];turn=np.convolve(turn.astype(int),np.ones(5,int),mode='same')>0
        phases=np.where(np.arange(len(rows))>=len(rows)-12,2,np.where(turn,1,0))
        for j,x in enumerate(rows):
            for k,v in [('rays',x['observations'][0]),('vec',x['observations'][1]),('actions',x['action']),('spawns',s),('takes',take),('phases',phases[j])]:data[k].append(v)
        manifest.append(dict(**r,take=take,summary_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert all(c==2 for c in counts.values()),counts
    np.savez_compressed(ROOT/'training.npz',**{k:np.asarray(v,dtype=np.int32 if k in ['spawns','takes','phases'] else np.float32) for k,v in data.items()})
    report=dict(successful_takes=16,rows=len(data['actions']),per_start=counts,files=manifest,excluded=excluded,holdout_demonstrations=0,validation='Independent paired full-start Unity rollouts; no held-out demonstration score',training_sha256=hashlib.sha256((ROOT/'training.npz').read_bytes()).hexdigest())
    (ROOT/'data-audit.json').write_text(json.dumps(report,indent=2));return report
def load(path,sequence_length,expected_behavior_spec=None):
    assert sequence_length==1 and [tuple(x.shape) for x in expected_behavior_spec.observation_specs]==[(250,),(242,)]
    assert hashlib.sha256((ROOT/'training.npz').read_bytes()).hexdigest()==json.loads((ROOT/'data-audit.json').read_text())['training_sha256']
    d=np.load(ROOT/'training.npz');n=len(d['actions']);b=AgentBuffer()
    for k,v in {ObsUtil.get_name_at(0):d['rays'],ObsUtil.get_name_at(1):d['vec'],BufferKey.CONTINUOUS_ACTION:d['actions'],BufferKey.PREV_ACTION:np.empty((n,0),np.float32),BufferKey.DONE:np.zeros(n,bool),BufferKey.ENVIRONMENT_REWARDS:np.zeros(n,np.float32),'spawn':d['spawns'],'take':d['takes'],'phase':d['phases']}.items():b[k].extend(v)
    return expected_behavior_spec,b
def sample(spawn,take,phase,rng):
    result=[]
    for s in range(1,9):
        ts=np.unique(take[spawn==s]);assert len(ts)==2
        for t in ts:
            pool=np.flatnonzero((spawn==s)&(take==t));selected=[]
            for ph in [1,2]:
                choices=pool[phase[pool]==ph];selected.extend(rng.choice(choices,min(4,len(choices)),replace=False))
            remain=pool[~np.isin(pool,selected)];selected.extend(rng.choice(remain,16-len(selected),replace=False));result.extend(selected)
    return np.asarray(result)
def update(self):
    from MazeProtectedRecovery import mean_action
    call=getattr(self,'human_calls',0);rng=np.random.default_rng(39700+call);b=self.demonstration_buffer
    spawn=np.asarray(b['spawn']);take=np.asarray(b['take']);phase=np.asarray(b['phase']);losses=[]
    for _ in range(128):
        ix=sample(spawn,take,phase,rng);obs=[torch.tensor(np.asarray(b[ObsUtil.get_name_at(i)])[ix],dtype=torch.float32) for i in range(2)]
        target=torch.tensor(np.asarray(b[BufferKey.CONTINUOUS_ACTION])[ix],dtype=torch.float32);pred=mean_action(self.policy.actor,obs);loss=(pred-target).square().mean()
        self.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(),1);self.optimizer.step();losses.append(float(loss.detach()))
    self.human_calls=call+1;self.has_updated=True
    with (RUN_ROOT/'bc-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),minibatches=128,examples=32768,first_loss=losses[0],last_loss=losses[-1],loss=float(np.mean(losses))))+'\n')
    return {'Losses/Human BC':float(np.mean(losses))}
