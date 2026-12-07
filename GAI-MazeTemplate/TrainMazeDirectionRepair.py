"""Prepared expert/retention targets. Training is gated on representation/readiness checks."""
from copy import deepcopy
import torch
from torch import nn
import TrainMazeNormalizedSpeed as speed
from MazeOrbitDemonstrations import KIND_KEY
from mlagents.trainers.buffer import BufferKey
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.ppo.trainer import PPOTrainer
from MazePreparedDemonstrations import REPAIR_KEY,prepared_demo_to_buffer

def prepared_objective(predicted,reference,expert,supervise_expert):
    """Successful expert trajectories supply their actual actions; no spatial/angle filter."""
    mask=supervise_expert.reshape(-1)>0
    target=torch.where(mask[:,None],expert,reference.detach())
    error=(predicted-target).square().sum(1)
    terms=[error[m].mean() for m in [mask,~mask] if m.any()]
    return torch.stack(terms).mean()

PRIOR_RUN='MazeCornerSpeed_01'
class DirectionRepairMean(speed.SpeedScaledMean):
    def __init__(self,base):
        super().__init__(base)
        self.turn_head=nn.Sequential(nn.Linear(base.in_features,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.turn_head[-1].weight);nn.init.zeros_(self.turn_head[-1].bias)
    def forward(self,x):
        v=super().forward(x)
        angle=.04*torch.tanh(self.turn_head(x))
        c,s=torch.cos(angle),torch.sin(angle)
        return torch.cat([c*v[:,:1]-s*v[:,1:],s*v[:,:1]+c*v[:,1:]],dim=1)

def add_direction_head(actor):
    d=actor.action_model._continuous_distribution
    d.mu=DirectionRepairMean(d.mu)
    for n,p in actor.named_parameters():p.requires_grad_('.turn_head.' in n)

def focus_samples(obs):
    """Legacy spatial mask retained solely for reproducing historical audits."""
    p=obs[1][:,2:4]*30
    centers=p.new_tensor([[11.984,10.5],[6.014,5.5],[1.067,-3.135]])
    return ((p[:,None,:]-centers).square().sum(2).min(1).values<4**2)&(obs[1][:,6:14].min(1).values>.99)

def repair_update(self,batch,n_sequences):
    if not hasattr(self,'repair_reference'):
        self.repair_reference=deepcopy(self.policy.actor)
        self.repair_reference.load_state_dict(torch.load(f'results/{PRIOR_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'],strict=False)
        last=self.repair_reference.action_model._continuous_distribution.mu.turn_head[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        self.repair_reference.requires_grad_(False);self.repair_reference.action_model._deterministic=True
    obs=[ModelUtils.list_to_tensor(o) for o in ObsUtil.from_buffer(batch,2)]
    expert=ModelUtils.list_to_tensor(batch[BufferKey.CONTINUOUS_ACTION])
    def action(actor,o):return actor.get_action_and_stats(o,sequence_length=1)[0].continuous_tensor/3
    with torch.no_grad():base=action(self.repair_reference,obs)
    pred=action(self.policy.actor,obs)
    loss=prepared_objective(pred,base,ModelUtils.list_to_tensor(batch[BufferKey.CONTINUOUS_ACTION]),ModelUtils.list_to_tensor(batch[REPAIR_KEY]))
    for group in self.optimizer.param_groups:group['lr']=.00005
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}

def install_direction_training():
    original=PPOTrainer.create_policy
    def create(self,*args,**kwargs):
        policy=original(self,*args,**kwargs);add_direction_head(policy.actor);return policy
    PPOTrainer.create_policy=create
    speed.imitation._original_update_batch=repair_update
    speed.imitation.bc_module.demo_to_buffer=prepared_demo_to_buffer

if __name__=='__main__':
    import json
    from pathlib import Path
    readiness=Path('Diagnostics/DataPreparation/readiness.json')
    if not readiness.exists() or not json.loads(readiness.read_text(encoding='utf-8-sig')).get('ready_for_training',False):
        raise SystemExit('Data/architecture readiness gate is not passed. No training started.')
    install_direction_training();speed.install();speed.imitation.main()
