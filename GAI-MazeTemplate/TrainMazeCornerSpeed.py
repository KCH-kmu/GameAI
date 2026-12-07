"""Preserve successful speed gains, protect corner approaches during training.
No geometry or hand-written corner rules run in the exported neural policy.
"""
import json
from pathlib import Path
from copy import deepcopy
import torch
from torch import nn
import TrainMazeNormalizedSpeed as speed
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.utils import ModelUtils

PRIOR_RUN='MazeNormalizedSpeed_01'
def protected_samples(obs,geometry):
    pos=obs[1][:,2:4]*30
    walls=torch.tensor([[w['x0'],w['x1'],w['z0'],w['z1']] for w in geometry['walls']],device=pos.device,dtype=pos.dtype)
    dx=torch.maximum(torch.maximum(walls[:,0]-pos[:,0,None],pos[:,0,None]-walls[:,1]),torch.zeros_like(pos[:,0,None]))
    dz=torch.maximum(torch.maximum(walls[:,2]-pos[:,1,None],pos[:,1,None]-walls[:,3]),torch.zeros_like(pos[:,1,None]))
    near_wall=(dx.square()+dz.square()).min(1).values<1.5**2
    corners=torch.cat([walls[:,[0,2]],walls[:,[0,3]],walls[:,[1,2]],walls[:,[1,3]]],0)
    near_corner=(pos[:,None,:]-corners[None,:,:]).square().sum(2).min(1).values<4.0**2
    return near_wall|near_corner|(obs[1][:,6:14].min(1).values<.99)

def ratio(pred,base):return (pred*base).sum(1)/base.square().sum(1).clamp(min=1e-6)

def corner_update(self,batch,n_sequences):
    if not hasattr(self,'corner_base'):
        self.corner_base=deepcopy(self.policy.actor)
        self.corner_base.load_state_dict(torch.load(f'results/{speed.BASE_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'],strict=False)
        last=self.corner_base.action_model._continuous_distribution.mu.speed_head[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        self.corner_prior=deepcopy(self.policy.actor)
        self.corner_prior.load_state_dict(torch.load(f'results/{PRIOR_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'])
        for actor in [self.corner_base,self.corner_prior]:
            actor.requires_grad_(False);actor.action_model._deterministic=True
        self.corner_geometry=json.loads(Path('Diagnostics/normalized-map-geometry.json').read_text())
    obs=[ModelUtils.list_to_tensor(o) for o in ObsUtil.from_buffer(batch,2)]
    augmented=[obs[0],obs[1].clone()]
    augmented[1][:,4:6]=(augmented[1][:,4:6]+.13*torch.randn_like(augmented[1][:,4:6])).clamp(-1,1)
    def action(actor,o):return actor.get_action_and_stats(o,sequence_length=1)[0].continuous_tensor/3
    with torch.no_grad():
        base=action(self.corner_base,obs);prior=action(self.corner_prior,obs)
        protected=protected_samples(obs,self.corner_geometry)
        clear=speed.clear_straight_samples(obs,base,self.corner_geometry)&~protected
        target=ratio(prior,base)
        target=torch.where(clear,torch.maximum(target,torch.full_like(target,1.10)),target)
        target=torch.where(protected,torch.ones_like(target),target)
        weight=torch.where(protected,torch.full_like(target,32.),torch.full_like(target,2.))
        base_aug=action(self.corner_base,augmented);prior_aug=action(self.corner_prior,augmented)
        target_aug=torch.where(protected,torch.ones_like(target),ratio(prior_aug,base_aug))
    gain=ratio(action(self.policy.actor,obs),base)
    gain_aug=ratio(action(self.policy.actor,augmented),base_aug)
    loss=((gain-target).square()*weight).mean()+.5*((gain_aug-target_aug).square()*weight).mean()
    for group in self.optimizer.param_groups:group['lr']=.00005
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}

def install_corner_training():
    speed.install_speed_training()
    speed.imitation._original_update_batch=corner_update

if __name__=='__main__':
    install_corner_training();speed.install();speed.imitation.main()
