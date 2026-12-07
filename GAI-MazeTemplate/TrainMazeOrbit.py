"""Recover off-route states and reduce sensitivity to previous velocity.
The environment directly sets the next horizontal velocity; small changes to
previous velocity should not reverse an otherwise safe expert direction.
"""
import math
from copy import deepcopy
import TrainMazeImitation
from MazeOrbitDemonstrations import orbit_demo_to_buffer
from MazeExactBudget import install
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.torch_utils import torch
from MazeSharedDemonstrations import PRESERVE_KEY
SIGMA_KEY='action_model._continuous_distribution.log_sigma'
REFERENCE_RUN='MazeLate_01'
TARGET_ENV_STD=.015
def split_groups(obj):
    sigma=obj.policy.actor.action_model._continuous_distribution.log_sigma
    obj.optimizer.param_groups[0]['params']=[p for p in obj.optimizer.param_groups[0]['params'] if p is not sigma]
    obj.optimizer.add_param_group({'params':[sigma],'lr':.003})
_init=TrainMazeImitation.BCModule.__init__
def init(self,*args,**kwargs):
    _init(self,*args,**kwargs);split_groups(self)
def augmented_update(self,batch,n_sequences):
    if not hasattr(self,'orbit_reference'):
        self.orbit_reference=deepcopy(self.policy.actor)
        self.orbit_reference.load_state_dict(torch.load(f'results/{REFERENCE_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'])
        self.orbit_reference.requires_grad_(False);self.orbit_reference.action_model._deterministic=True
    obs=[ModelUtils.list_to_tensor(o) for o in ObsUtil.from_buffer(batch,2)]
    expert=AgentAction.from_buffer(batch).continuous_tensor
    pred=self.policy.actor.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor/3
    changed=[obs[0],obs[1].clone()]
    changed[1][:,4:6]=(changed[1][:,4:6]+torch.randn_like(changed[1][:,4:6])*.15).clamp(-1,1)
    augmented=self.policy.actor.get_action_and_stats(changed,sequence_length=1)[0].continuous_tensor/3
    loss=torch.nn.functional.mse_loss(pred,expert)+.05*torch.nn.functional.mse_loss(augmented,expert)
    with torch.no_grad():reference=self.orbit_reference.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor/3
    preserve=ModelUtils.list_to_tensor(batch[PRESERVE_KEY]).reshape(-1)
    loss=loss+50*((pred-reference).square().mean(1)*preserve).sum()/preserve.sum().clamp(min=1)
    sigma=self.policy.actor.action_model._continuous_distribution.log_sigma
    loss=loss+.05*((sigma-math.log(3*TARGET_ENV_STD))**2).mean()
    self.optimizer.param_groups[0]['lr']=self.current_lr
    self.optimizer.param_groups[1]['lr']=.003
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}
def install_orbit():
    TrainMazeImitation.BCModule.__init__=init
    TrainMazeImitation._original_update_batch=augmented_update
    TrainMazeImitation.bc_module.demo_to_buffer=orbit_demo_to_buffer
if __name__=='__main__':install_orbit();install();TrainMazeImitation.main()
