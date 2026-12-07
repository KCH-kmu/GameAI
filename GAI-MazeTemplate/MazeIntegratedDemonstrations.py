"""Approved TRAIN package only; balanced replay with soft successful-action anchors."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeProtectedRecovery import mean_action
ROOT=Path('Diagnostics/IntegratedGrowth');RUN_ROOT=ROOT/'round1'
DATA=None;REFERENCE=None;ANCHORS=None
def load(path,sequence_length,expected_behavior_spec=None):
    global DATA,ANCHORS
    plan=json.loads((ROOT/'plan.json').read_text());assert str(path).replace('\\','/')==plan['dataset'].replace('\\','/')
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==plan['dataset_sha256']
    assert sequence_length==1 and [tuple(o.shape) for o in expected_behavior_spec.observation_specs]==[(250,),(242,)]
    DATA=dict(np.load(path));assert np.isclose(DATA['sample_weight'].sum(),1)
    if 'success_anchor_dataset' in plan:
        ap=Path(plan['success_anchor_dataset']);assert hashlib.sha256(ap.read_bytes()).hexdigest()==plan['success_anchor_sha256'];ANCHORS=dict(np.load(ap))
    b=AgentBuffer();n=256
    # BC uses custom weighted sampling of the full approved package, not this placeholder slice.
    for k,v in {ObsUtil.get_name_at(0):DATA['rays'][:n],ObsUtil.get_name_at(1):DATA['vec'][:n],BufferKey.CONTINUOUS_ACTION:DATA['actions'][:n],BufferKey.PREV_ACTION:np.empty((n,0),np.float32),BufferKey.DONE:np.zeros(n,bool),BufferKey.ENVIRONMENT_REWARDS:np.zeros(n,np.float32)}.items():b[k].extend(v)
    return expected_behavior_spec,b
def update(self):
    call=getattr(self,'integration_calls',0);rng=np.random.default_rng(91771+call);losses=[];anchors=[];changes=0
    for _ in range(8):
        chosen=[]
        for spawn in range(1,9):
            ix=np.flatnonzero(DATA['spawn']==spawn);w=DATA['sample_weight'][ix];chosen.extend(rng.choice(ix,32,replace=True,p=w/w.sum()))
        ix=np.array(chosen);obs=[torch.tensor(DATA[k][ix]) for k in ['rays','vec']];target=torch.tensor(DATA['actions'][ix])
        with torch.no_grad():reference=mean_action(REFERENCE,obs)
        pred=mean_action(self.policy.actor,obs)
        imitation=(pred-target).square().mean()
        mask=torch.tensor((DATA['source_kind'][ix]==0))&((target-reference).norm(dim=1)<.2)
        per=(pred-reference).square().mean(1)*torch.tensor(np.where(DATA['spawn'][ix]==6,2.,1.),dtype=torch.float32)
        anchor=per[mask].mean() if mask.any() else per.mean()*0
        if ANCHORS is not None:
            ax=[]
            for spawn in np.unique(ANCHORS['spawn']):
                pool=np.flatnonzero(ANCHORS['spawn']==spawn);takes=np.unique(ANCHORS['take'][pool])
                for take in rng.choice(takes,4,replace=True):
                    choices=pool[ANCHORS['take'][pool]==take];ax.extend(rng.choice(choices,8,replace=True))
            ax=np.asarray(ax);ao=[torch.tensor(ANCHORS[k][ax]) for k in ['rays','vec']]
            with torch.no_grad():ar=mean_action(REFERENCE,ao)
            ap=mean_action(self.policy.actor,ao);aw=torch.tensor(np.where(ANCHORS['spawn'][ax]==6,2.,1.),dtype=torch.float32)
            anchor=((ap-ar).square().mean(1)*aw).mean()
        loss=imitation+(20 if ANCHORS is not None else 1)*anchor
        before=[p.detach().clone() for p in self.policy.actor.parameters() if p.requires_grad]
        self.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in self.policy.actor.parameters() if p.requires_grad],1.);self.optimizer.step()
        changes+=int(any(not torch.equal(a,b) for a,b in zip(before,[p for p in self.policy.actor.parameters() if p.requires_grad])))
        losses.append(float(imitation.detach()));anchors.append(float(anchor.detach()))
    self.integration_calls=call+1;self.has_updated=True
    with (RUN_ROOT/'bc-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),call=call,minibatches=8,examples=2048,changed_updates=changes,imitation=float(np.mean(losses)),anchor=float(np.mean(anchors))))+'\n')
    return {'Losses/Integrated imitation':np.mean(losses),'Losses/Successful action anchor':np.mean(anchors)}
