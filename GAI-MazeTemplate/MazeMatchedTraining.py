"""Explicit, opt-in matched recovery BC. No held-out trajectories enter gradients."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from mlagents.trainers.buffer import BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeMatchedDemonstrations import load_matched_sequences
import MazePreparedDemonstrations as prepared
from MazeSharedDemonstrations import PRESERVE_KEY
import MazeProtectedRecovery as protected
from MazeRecoveryObjectives import recovery_objective
from MazeContactRecovery import NORMAL_KEY,ACTIVE_KEY,separation_loss

MATCHED_KEY='maze_matched_recovery_source'
OUTPUT=Path('Diagnostics/MatchedTraining')

def append_matched(buffer,sequences):
    """Keep every original row; append each verified teacher row exactly once.

    JSON action[t] already corresponds to observation[t]; no .demo time shift.
    Environment rewards are unavailable and set to zero: these samples are BC
    targets only, never PPO/critic transitions. Last action precedes verified Goal.
    """
    original=buffer.num_experiences
    buffer[MATCHED_KEY].extend(np.zeros(original,dtype=np.float32))
    buffer[NORMAL_KEY].extend(np.zeros((original,2),dtype=np.float32))
    buffer[ACTIVE_KEY].extend(np.zeros(original,dtype=np.float32))
    source=int(max(buffer[prepared.SOURCE_KEY]))+1
    file_id=int(max(buffer[prepared.FILE_KEY]))+1
    records=[]
    expected={BufferKey.DONE,BufferKey.ENVIRONMENT_REWARDS,ObsUtil.get_name_at(0),ObsUtil.get_name_at(1),BufferKey.CONTINUOUS_ACTION,BufferKey.PREV_ACTION,
        prepared.SPAWN_KEY,PRESERVE_KEY,prepared.KIND_KEY,prepared.SOURCE_KEY,prepared.FILE_KEY,prepared.EPISODE_KEY,prepared.ROW_KEY,prepared.REPAIR_KEY,prepared.VERIFIED_KEY,prepared.FOCUS_KEY,prepared.PHASE_KEY,MATCHED_KEY,NORMAL_KEY,ACTIVE_KEY}
    if set(buffer.keys())!=expected:raise ValueError('Unexpected replay schema')
    for seq in sequences:
        n=len(seq['actions']);done=np.zeros(n,bool);done[-1]=True
        values={BufferKey.DONE:done,BufferKey.ENVIRONMENT_REWARDS:np.zeros(n,np.float32),ObsUtil.get_name_at(0):seq['observations'][0],ObsUtil.get_name_at(1):seq['observations'][1],BufferKey.CONTINUOUS_ACTION:seq['actions'],BufferKey.PREV_ACTION:np.empty((n,0),np.float32),
            prepared.SPAWN_KEY:np.full(n,seq['spawn']),PRESERVE_KEY:np.zeros(n),prepared.KIND_KEY:np.full(n,6),prepared.SOURCE_KEY:np.arange(source,source+n),prepared.FILE_KEY:np.full(n,file_id),prepared.EPISODE_KEY:np.zeros(n,int),prepared.ROW_KEY:np.arange(n),prepared.REPAIR_KEY:np.ones(n),prepared.VERIFIED_KEY:np.ones(n),prepared.FOCUS_KEY:np.ones(n),prepared.PHASE_KEY:np.where(seq['seconds']<2.,1,2),MATCHED_KEY:np.ones(n)}
        values[NORMAL_KEY]=seq.get('contact_normals',np.zeros((n,2),np.float32));values[ACTIVE_KEY]=seq.get('contact_active',np.zeros(n,np.float32))
        for k,v in values.items():buffer[k].extend(v)
        records.append(dict(case_id=seq['case_id'],spawn=seq['spawn'],file_id=file_id,rows=n,source=str(seq['source']),sha256=hashlib.sha256(seq['source'].read_bytes()).hexdigest()))
        source+=n;file_id+=1
    ids=np.asarray(buffer[prepared.SOURCE_KEY]);assert len(ids)==len(set(ids))
    assert all(len(v)==buffer.num_experiences for v in buffer.values())
    return records

def matched_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    spec,buffer=prepared.prepared_demo_to_buffer(path,sequence_length,expected_behavior_spec)
    original=buffer.num_experiences
    from MazePolicyRecoveryData import load_policy_recovery_sequences
    records=append_matched(buffer,load_matched_sequences()+load_policy_recovery_sequences())
    split=json.loads(Path('Diagnostics/MatchedRecovery/split-manifest.json').read_text())
    recovery_split=json.loads(Path('Diagnostics/RecoveryGate/split-manifest.json').read_text())
    held={x['case_id'] for x in split['held_out']}|{x['case_id'] for key in ['development','sealed_final'] for x in recovery_split[key]};used={x['case_id'] for x in records}
    assert not held&used
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/'data-audit.json').write_text(json.dumps(dict(original_rows_preserved=original,teacher_rows=sum(x['rows'] for x in records),total_rows=buffer.num_experiences,unique_rows=buffer.num_experiences,held_out_cases_excluded=sorted(held),case_overlap=[],files=records,per_start_rows={str(s):int((np.asarray(buffer[prepared.SPAWN_KEY])==s).sum()) for s in range(1,9)},balance='Objectives are averaged per start, not pooled by row count. Matched objectives average episodes and phases equally.'),indent=2))
    return spec,buffer

class MatchedRecoveryData(protected.RecoveryData):
    def __init__(self,actor,buffer):
        super().__init__(actor,buffer)
        self.matched=np.asarray(buffer[MATCHED_KEY])>0
        self.contact_normals=torch.as_tensor(np.asarray(buffer[NORMAL_KEY]),dtype=torch.float32,device=self.expert.device)
        self.contact_active=np.asarray(buffer[ACTIVE_KEY])>0
        if any(not ((self.spawn==s)&self.matched).any() for s in [1,4,5,6,8]):raise ValueError('Missing matched recovery start')
    def contact_objective(self,actor,start):
        indices=np.flatnonzero((self.spawn==start)&self.contact_active)
        if not len(indices):return None
        terms=[]
        for file in np.unique(self.file[indices]):
            ix=indices[self.file[indices]==file]
            terms.append(separation_loss(self.actions(actor,ix),self.expert[ix],self.contact_normals[ix]))
        return torch.stack(terms).mean()
    def focused_gradients(self,actor):
        params=[p for p in actor.parameters() if p.requires_grad];grads=[]
        for s in [1,4]:
            ix=np.flatnonzero((self.spawn==s)&self.matched)
            values,labels=self.recovery_terms(actor,ix)
            grads.append(protected.flat_gradient(recovery_objective(values,labels),params).detach())
        return torch.stack(grads)
    @torch.no_grad()
    def evaluate_focused(self,actor):
        # Includes all legacy + new episode/phase/component guards from the parent.
        values,drift,segments,reference=super().evaluate_focused(actor)
        new=[]
        for s in [1,4]:
            ix=np.flatnonzero((self.spawn==s)&self.matched)
            terms,labels=self.recovery_terms(actor,ix)
            new.append(recovery_objective(terms,labels))
        # Preserve legacy focused scores too; last two are strictly new targets.
        return torch.cat([values,torch.stack(new).cpu()]),drift,segments,reference

def add_matched_head(actor):
    from MazeAnchoredRecovery import add_anchored_head
    # Trainer setup and audit construction consume different amounts of RNG.
    # Isolate the head seed so a preflight actually certifies the head we train.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        add_anchored_head(actor)

def install():
    protected.RecoveryData=MatchedRecoveryData
    protected.add_joint_head=add_matched_head
    protected.constrained_recovery_direction=lambda balanced,segments,focus: protected.linear_program_recovery_direction(balanced,segments,focus,guard_fraction=.1)[0]
    protected.install()
    import TrainMazeImitation as imitation
    imitation.bc_module.demo_to_buffer=matched_demo_to_buffer
    from MazeRecoveryUpdates import scheduled_update
    imitation.bc_module.BCModule.update=scheduled_update
