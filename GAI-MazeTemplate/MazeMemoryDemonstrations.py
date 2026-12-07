import json,hashlib
from pathlib import Path
import numpy as np,torch
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
ROOT=Path('Diagnostics/MemoryPilot');RUN_ROOT=ROOT/'round1'
def prepare():
    train={k:[] for k in ['rays','vec','actions','spawns','kinds']};val={k:[] for k in train};manifest=[];history_checks=0
    files=sorted((ROOT/'recordings').glob('*.json'));assert len(files)==72
    for p in files:
        r=json.loads(p.read_text());assert r['outcome']=='StageEntry',str(p)
        rows=r['rows'];assert len(rows[0]['observations'][1])==242
        assert np.count_nonzero(rows[0]['observations'][1][71:])==0, 'History leaked across reset'
        for i,x in enumerate(rows):
            obs=np.asarray(x['observations'][1]);assert np.isfinite(obs).all()
            assert np.max(np.abs(obs[2:4]*30-np.asarray(x['position'])[[0,2]]))<.002
            if i>=5:
                prior=rows[i-5];history=np.asarray(prior['observations'][1][14:71])
                if abs(x['t']-prior['t']-.5)<.002:
                    assert np.max(np.abs(obs[71:128]-history))<.0001,'Misaligned observation history'
                    history_checks+=1
        dest=val if r['variant']%4==3 else train
        kind=0 if r['variant']>=8 else (1 if r['branched'] else 2)
        kept=[x for x in rows if kind!=1 or x['phase']=='recovery'];assert len(kept)>=5
        for x in kept:
            for k,v in [('rays',x['observations'][0]),('vec',x['observations'][1]),('actions',x['action']),('spawns',r['spawn']),('kinds',kind)]:dest[k].append(v)
        manifest.append(dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),kind=kind,partition='validation' if r['variant']%4==3 else 'train',rows=len(kept),pose_error=r.get('pose_error',0)))
    key=lambda a,b:hashlib.sha256(np.asarray(a,np.float32).tobytes()+np.asarray(b,np.float32).tobytes()).hexdigest()
    held={key(a,b) for a,b in zip(val['rays'],val['vec'])};seen=set();keep=[]
    for i,(a,b,c) in enumerate(zip(train['rays'],train['vec'],train['actions'])):
        obs=key(a,b);k=obs+np.asarray(c,np.float32).tobytes().hex()
        if obs in held or k in seen:continue
        seen.add(k);keep.append(i)
    packed={k:np.asarray(v,dtype=np.int32 if k in ['spawns','kinds'] else np.float32)[keep] for k,v in train.items()}
    np.savez_compressed(ROOT/'training.npz',**packed);np.savez_compressed(ROOT/'validation.npz',**{k:np.asarray(v) for k,v in val.items()})
    report=dict(files=manifest,training_rows=len(keep),validation_rows=len(val['actions']),history_checks=history_checks,vector_size=242,ray_size=250,heldout_overlap=0,final_holdouts_used=False,training_sha256=hashlib.sha256((ROOT/'training.npz').read_bytes()).hexdigest())
    (ROOT/'data-audit.json').write_text(json.dumps(report,indent=2));return report
def load(path,sequence_length,expected_behavior_spec=None):
    assert sequence_length==1 and [tuple(x.shape) for x in expected_behavior_spec.observation_specs]==[(250,),(242,)]
    d=np.load(ROOT/'training.npz');n=len(d['actions']);b=AgentBuffer()
    for k,v in {ObsUtil.get_name_at(0):d['rays'],ObsUtil.get_name_at(1):d['vec'],BufferKey.CONTINUOUS_ACTION:d['actions'],BufferKey.PREV_ACTION:np.empty((n,0),np.float32),BufferKey.DONE:np.zeros(n,bool),BufferKey.ENVIRONMENT_REWARDS:np.zeros(n,np.float32),'spawn':d['spawns'],'kind':d['kinds']}.items():b[k].extend(v)
    return expected_behavior_spec,b
def sample(spawn,kind,rng):
    result=[]
    for s in range(1,9):
        for k,count in ([(0,8),(1,8),(2,16)] if s==6 else [(0,16),(1,16)]):
            pool=np.flatnonzero((spawn==s)&(kind==k));assert len(pool)>=count
            result.extend(rng.choice(pool,count,replace=False))
    return np.asarray(result)
def update(self):
    from MazeProtectedRecovery import mean_action
    call=getattr(self,'memory_calls',0);rng=np.random.default_rng(29700+call);b=self.demonstration_buffer
    spawn=np.asarray(b['spawn']);kind=np.asarray(b['kind']);losses=[]
    for _ in range(16):
        ix=sample(spawn,kind,rng);obs=[torch.tensor(np.asarray(b[ObsUtil.get_name_at(i)])[ix],dtype=torch.float32) for i in range(2)]
        target=torch.tensor(np.asarray(b[BufferKey.CONTINUOUS_ACTION])[ix],dtype=torch.float32)
        pred=mean_action(self.policy.actor,obs);w=torch.tensor(np.where(kind[ix]==2,4.,1.),dtype=torch.float32)
        loss=((pred-target).square().mean(1)*w).sum()/w.sum()
        self.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(),1);self.optimizer.step();losses.append(float(loss.detach()))
    self.memory_calls=call+1;self.has_updated=True
    with (RUN_ROOT/'bc-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),minibatches=16,examples=4096,loss=float(np.mean(losses))))+'\n')
    return {'Losses/Memory BC':float(np.mean(losses))}
