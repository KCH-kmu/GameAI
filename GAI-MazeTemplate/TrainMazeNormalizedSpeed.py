"""Train a sensor-conditioned speed head; preserve the learned direction network.
Geometry is used only to label offline demonstration samples. The exported policy
contains neural layers only and receives the original sensor observations.
"""
import json
from pathlib import Path
import torch
from torch import nn
import TrainMazeImitation as imitation
from MazeExactBudget import install
from MazeOrbitDemonstrations import orbit_demo_to_buffer
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.utils import ModelUtils

BASE_RUN='MazeOrbitStable_01'
class SpeedScaledMean(nn.Linear):
    def __init__(self,base):
        super().__init__(base.in_features,base.out_features)
        self.weight.data.copy_(base.weight.data);self.bias.data.copy_(base.bias.data)
        self.speed_head=nn.Sequential(nn.Linear(base.in_features,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.speed_head[-1].weight);nn.init.zeros_(self.speed_head[-1].bias)
    def forward(self,x):
        return nn.functional.linear(x,self.weight,self.bias)*(1+.15*torch.tanh(self.speed_head(x)))

def add_speed_head(actor):
    d=actor.action_model._continuous_distribution
    d.mu=SpeedScaledMean(d.mu)
    for name,p in actor.named_parameters():p.requires_grad_('.speed_head.' in name)

def clear_straight_samples(obs,reference,geometry):
    """Training labels only: safe floor and a collision-free forward corridor."""
    vector=obs[1];pos=vector[:,2:4]*30
    direction=reference/reference.norm(dim=1,keepdim=True).clamp(min=1e-6)
    velocity=vector[:,4:6]
    alignment=(direction*velocity/velocity.norm(dim=1,keepdim=True).clamp(min=1e-6)).sum(1)
    safe=(vector[:,6:14].min(1).values>.99)&(alignment>.995)&(reference.norm(dim=1)>.4)
    # A narrow corridor ahead of the already learned movement; never a goal route.
    distances=torch.arange(7,device=pos.device,dtype=pos.dtype)*.5
    p=pos[:,None,:]+distances[None,:,None]*direction[:,None,:]
    safe &= p.abs().amax(dim=(1,2))<28.5
    walls=torch.tensor([[w['x0']-.85,w['x1']+.85,w['z0']-.85,w['z1']+.85] for w in geometry['walls']],device=pos.device,dtype=pos.dtype)
    px,pz=p[:,:,None,0],p[:,:,None,1]
    unsafe=(px>=walls[:,0])&(px<=walls[:,1])&(pz>=walls[:,2])&(pz<=walls[:,3])
    safe &= ~unsafe.any(dim=2).any(dim=1)
    return safe

def speed_update(self,batch,n_sequences):
    if not hasattr(self,'speed_reference'):
        from copy import deepcopy
        self.speed_reference=deepcopy(self.policy.actor)
        # Zero speed head makes this an exact copy of the accepted baseline.
        state=torch.load(f'results/{BASE_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy']
        self.speed_reference.load_state_dict(state,strict=False)
        last=self.speed_reference.action_model._continuous_distribution.mu.speed_head[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        self.speed_reference.requires_grad_(False);self.speed_reference.action_model._deterministic=True
        self.speed_geometry=json.loads(Path('Diagnostics/normalized-map-geometry.json').read_text())
    obs=[ModelUtils.list_to_tensor(o) for o in ObsUtil.from_buffer(batch,2)]
    with torch.no_grad():
        base=self.speed_reference.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor/3
        safe=clear_straight_samples(obs,base,self.speed_geometry)
        target=1+.12*safe.float()
        weight=torch.where(safe,torch.ones_like(target),torch.full_like(target,8.))
    pred=self.policy.actor.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor/3
    gain=(pred*base).sum(1)/base.square().sum(1).clamp(min=1e-6)
    loss=((gain-target).square()*weight).mean()
    for group in self.optimizer.param_groups:group['lr']=.0001
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}

def install_speed_training():
    original=PPOTrainer.create_policy
    def create(self,*args,**kwargs):
        policy=original(self,*args,**kwargs);add_speed_head(policy.actor);return policy
    PPOTrainer.create_policy=create
    imitation._original_update_batch=speed_update
    imitation.bc_module.demo_to_buffer=orbit_demo_to_buffer

if __name__=='__main__':
    install_speed_training();install();imitation.main()
