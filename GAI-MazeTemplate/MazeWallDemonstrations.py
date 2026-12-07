"""BC-only physical wall recoveries mixed with entrance routes and preserved S6."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
ROOT=Path('Diagnostics/WallRecovery10k')
RUN_ROOT=ROOT/'round1'
SPAWN='wall_spawn';KIND='wall_kind'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    old=np.load('Diagnostics/EntranceDemo10k/prefixes.npz')
    data={k:list(old[k]) for k in ['rays','vec','actions','spawns']};data['kinds']=[0]*len(old['actions'])
    validation={k:[] for k in data};manifest=[]
    files=sorted((ROOT/'recordings').glob('*.json'));assert len(files)==32
    for p in files:
        r=json.loads(p.read_text());s=r['spawn'];assert r['outcome']=='StageEntry',str(p)
        assert r['highest_stage']==1 and abs(r['stage_reward']-.1)<1e-5
        assert r['pose_error']<.03 and r['velocity_error']<.1
        dest=validation if r['variant']==3 else data
        kept=[x for x in r['rows'] if x['phase']=='recovery' or s==6]
        assert len(kept)>20
        for x in kept:
            assert len(x['observations'][0])==250 and len(x['observations'][1])==14
            assert np.max(np.abs(np.asarray(x['observations'][1])[2:4]*30-np.asarray(x['position'])[[0,2]]))<.002
            for k,v in [('rays',x['observations'][0]),('vec',x['observations'][1]),('actions',x['action']),('spawns',s),('kinds',2 if s==6 else 1)]:dest[k].append(v)
        manifest.append(dict(path=str(p),sha256=digest(p),spawn=s,variant=r['variant'],partition='validation' if r['variant']==3 else 'train',rows=len(kept),seconds=r['seconds'],pose_error=r['pose_error']))
    # Exact observations from validation never occur in the optimizer dataset.
    key=lambda a,b:hashlib.sha256(np.asarray(a,np.float32).tobytes()+np.asarray(b,np.float32).tobytes()).hexdigest()
    valkeys={key(a,b) for a,b in zip(validation['rays'],validation['vec'])};seen=set();keep=[]
    for i,(a,b,c) in enumerate(zip(data['rays'],data['vec'],data['actions'])):
        obskey=key(a,b);rowkey=obskey+np.asarray(c,np.float32).tobytes().hex()
        if obskey in valkeys or rowkey in seen:continue
        keep.append(i);seen.add(rowkey)
    packed={k:np.asarray(v,dtype=np.int32 if k in ['spawns','kinds'] else np.float32)[keep] for k,v in data.items()}
    np.savez_compressed(ROOT/'training.npz',**packed)
    np.savez_compressed(ROOT/'validation.npz',**{k:np.asarray(v) for k,v in validation.items()})
    counts={str(s):{str(k):int(np.sum((packed['spawns']==s)&(packed['kinds']==k))) for k in range(3)} for s in range(1,9)}
    assert all(counts[str(s)]['2' if s==6 else '1']>=24 for s in range(1,9))
    report=dict(training_rows=len(keep),validation_rows=len(validation['actions']),rows_removed=len(data['actions'])-len(keep),per_start_kind=counts,files=manifest,training_sha256=digest(ROOT/'training.npz'),ppo_demo_transitions=0,final_holdouts_used=False,validation_observation_overlap=0)
    (ROOT/'data-audit.json').write_text(json.dumps(report,indent=2));return report
def load(path,sequence_length,expected_behavior_spec=None):
    assert sequence_length==1 and expected_behavior_spec is not None
    assert [tuple(x.shape) for x in expected_behavior_spec.observation_specs]==[(250,),(14,)]
    assert digest(ROOT/'training.npz')==json.loads((ROOT/'data-audit.json').read_text())['training_sha256']
    d=np.load(ROOT/'training.npz');n=len(d['actions']);b=AgentBuffer()
    for k,v in {ObsUtil.get_name_at(0):d['rays'],ObsUtil.get_name_at(1):d['vec'],BufferKey.CONTINUOUS_ACTION:d['actions'],BufferKey.PREV_ACTION:np.empty((n,0),np.float32),BufferKey.DONE:np.zeros(n,bool),BufferKey.ENVIRONMENT_REWARDS:np.zeros(n,np.float32),SPAWN:d['spawns'],KIND:d['kinds']}.items():b[k].extend(v)
    return expected_behavior_spec,b
def sample(spawns,kinds,rng):
    out=[]
    for s in range(1,9):
        pool=np.flatnonzero(spawns==s);wanted=2 if s==6 else 1
        recovery=pool[kinds[pool]==wanted];old=pool[kinds[pool]==0]
        n=24 if s==6 else 16
        out.extend(rng.choice(recovery,n,replace=False));out.extend(rng.choice(old,32-n,replace=False))
    return np.asarray(out)
def update(self):
    from MazeProtectedRecovery import mean_action
    call=getattr(self,'wall_calls',0);rng=np.random.default_rng(19700+call);b=self.demonstration_buffer
    spawns=np.asarray(b[SPAWN]);kinds=np.asarray(b[KIND]);losses=[]
    for _ in range(64):
        ix=sample(spawns,kinds,rng);obs=[torch.as_tensor(np.asarray(b[ObsUtil.get_name_at(i)])[ix],dtype=torch.float32) for i in range(2)]
        target=torch.as_tensor(np.asarray(b[BufferKey.CONTINUOUS_ACTION])[ix],dtype=torch.float32)
        pred=mean_action(self.policy.actor,obs);weights=torch.tensor(np.where(kinds[ix]==2,4.,1.),dtype=torch.float32)
        loss=((pred-target).square().mean(1)*weights).sum()/weights.sum()
        self.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(),1.);self.optimizer.step();losses.append(float(loss.detach()))
    self.wall_calls=call+1;self.has_updated=True
    with (RUN_ROOT/'bc-updates.jsonl').open('a') as f:f.write(json.dumps(dict(call=call+1,step=int(self.policy.get_current_step()),minibatches=64,examples=16384,mean_loss=float(np.mean(losses))))+'\n')
    return {'Losses/Wall BC':float(np.mean(losses))}
