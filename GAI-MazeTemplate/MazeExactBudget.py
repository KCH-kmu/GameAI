"""Project-local PPO budget and verified recovery checkpoints; no Unity action changes."""
import hashlib,json,os,random,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from mlagents.torch_utils import torch
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.trainer.rl_trainer import RLTrainer

def bounded_trajectory(trajectory,remaining):
    if remaining<=0:return None,len(trajectory.steps)
    if len(trajectory.steps)<=remaining:return trajectory,0
    next_step=trajectory.steps[remaining]
    # A budget cut is a bootstrap boundary, never a fabricated goal/failure.
    return trajectory._replace(steps=trajectory.steps[:remaining],next_obs=next_step.obs,
        next_group_obs=[s.obs for s in next_step.group_status]),len(trajectory.steps)-remaining

def replace_with_retry(temp,path):
    # Windows sync/indexing processes can briefly hold an otherwise writable file.
    for attempt in range(12):
        try:
            os.replace(temp,path);return
        except PermissionError:
            if attempt==11:raise
            time.sleep(min(.02*(2**attempt),.32))

def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8') as f:json.dump(data,f,indent=2);f.flush();os.fsync(f.fileno())
    replace_with_retry(temp,path)

def checkpoint_step(path):
    saved=torch.load(path,weights_only=False)
    return int(saved['global_step']['_GlobalSteps__global_step'].item())

_process=PPOTrainer._process_trajectory
_advance=RLTrainer.advance
_checkpoint=RLTrainer._checkpoint
_add_policy=PPOTrainer.add_policy

def ensure_audit(self):
    if not hasattr(self,'maze_audit'):
        self.maze_audit={'limit':int(self.get_max_steps),'accepted_transitions':int(self.get_step),
            'discarded_queued_transitions':0,'checkpoints':[],'final_buffer_flush':0,
            'note':'Accepted agent transitions, not physics frames. Extra queued transitions are excluded from optimization.'}
        self.maze_next_save=(int(self.get_step)//10000+1)*10000

def write_audit(self):
    self.maze_audit['accepted_transitions']=int(self.get_step)
    atomic_json(Path(self.model_saver.model_path)/'step-audit.json',self.maze_audit)

def exact_process(self,trajectory):
    ensure_audit(self)
    selected,dropped=bounded_trajectory(trajectory,int(self.get_max_steps-self.get_step))
    self.maze_audit['discarded_queued_transitions']+=dropped
    if selected is not None:_process(self,selected)
    assert self.get_step<=self.get_max_steps

def verified_checkpoint(self):
    ensure_audit(self)
    result=_checkpoint(self)
    root=Path(self.model_saver.model_path);step=int(self.get_step)
    pt=root/f'{self.brain_name}-{step}.pt';onnx=pt.with_suffix('.onnx')
    assert checkpoint_step(pt)==step
    assert checkpoint_step(root/'checkpoint.pt')==step
    assert onnx.stat().st_size>0
    bc=self.optimizer.bc_module
    extra={'step':step,'update_buffer':self.update_buffer,'collected_rewards':{k:dict(v) for k,v in self.collected_rewards.items()},
        'bc_optimizer':bc.optimizer.state_dict() if bc else None,'numpy_rng':np.random.get_state(),
        'torch_rng':torch.get_rng_state(),'python_rng':random.getstate()}
    target=root/f'recovery-{step}.pt';temp=target.with_suffix('.tmp')
    with temp.open('wb') as f:torch.save(extra,f);f.flush();os.fsync(f.fileno())
    replace_with_retry(temp,target)
    assert torch.load(target,weights_only=False)['step']==step
    entry={'step':step,'checkpoint':pt.name,'recovery':target.name,'sha256':hashlib.sha256(pt.read_bytes()).hexdigest(),'verified':True}
    self.maze_audit['checkpoints']=[r for r in self.maze_audit['checkpoints'] if r['step']!=step]+[entry]
    write_audit(self)
    return result

def exact_advance(self):
    ensure_audit(self)
    _advance(self)
    if self.get_step==self.get_max_steps and self.is_training:
        # The final partial PPO buffer must be consumed before stopping.
        count=self.update_buffer.num_experiences
        if count:
            old=self.hyperparameters.batch_size
            try:
                self.hyperparameters.batch_size=min(old,count)
                self._update_policy()
            finally:self.hyperparameters.batch_size=old
            self.maze_audit['final_buffer_flush']=count
        self.is_training=False
    if self.get_step>=self.maze_next_save:
        self._checkpoint()
        self.maze_next_save=(int(self.get_step)//10000+1)*10000
    write_audit(self)

def add_policy_with_recovery(self,*args,**kwargs):
    result=_add_policy(self,*args,**kwargs)
    if self.load:
        root=Path(self.model_saver.model_path);step=int(self.get_step)
        audit=json.loads((root/'step-audit.json').read_text())
        if audit['accepted_transitions']!=step:
            raise RuntimeError('Unsaved accepted transitions exist: refusing silent step-budget replay.')
        extra=torch.load(root/f'recovery-{step}.pt',weights_only=False)
        assert extra['step']==step
        self.update_buffer=extra['update_buffer'];self.collected_rewards={k:defaultdict(float,v) for k,v in extra['collected_rewards'].items()}
        if self.optimizer.bc_module:self.optimizer.bc_module.optimizer.load_state_dict(extra['bc_optimizer'])
        np.random.set_state(extra['numpy_rng']);torch.set_rng_state(extra['torch_rng']);random.setstate(extra['python_rng'])
        self.maze_audit=audit;self.maze_next_save=(step//10000+1)*10000
    return result

def install():
    PPOTrainer._process_trajectory=exact_process
    PPOTrainer.advance=exact_advance
    PPOTrainer._checkpoint=verified_checkpoint
    PPOTrainer._maybe_save_model=lambda self,step:None
    PPOTrainer.add_policy=add_policy_with_recovery
