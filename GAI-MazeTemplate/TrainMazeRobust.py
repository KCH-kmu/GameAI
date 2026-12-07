"""PPO variance fine-tuning with an immutable successful mean policy.
Stochastic inference remains Gaussian with nonzero learned variance.
BC hooks supply variance regularization only in this phase, not mean imitation.
"""
import math,os
import TrainMazeImitation
from MazeLateDemonstrations import late_demo_to_buffer
from MazeExactBudget import install
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.torch_utils import torch
TARGET_ENV_STD=float(os.environ.get('MAZE_TARGET_STD','0.015'))
if not 0<TARGET_ENV_STD<.2:raise ValueError('Target standard deviation must remain positive')
SIGMA_KEY='action_model._continuous_distribution.log_sigma'

def freeze_mean(actor):
    for name,p in actor.named_parameters():p.requires_grad_(name==SIGMA_KEY)
    assert sum(p.numel() for p in actor.parameters() if p.requires_grad)==2

def variance_update(self,batch,n_sequences):
    sigma=self.policy.actor.action_model._continuous_distribution.log_sigma
    loss=((sigma-math.log(3*TARGET_ENV_STD))**2).mean()
    # Separate rate for two variance parameters; all mean parameters stay frozen.
    for group in self.optimizer.param_groups:group['lr']=.003
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}

def install_variance_training():
    original=PPOTrainer.create_policy
    def create_policy(self,*args,**kwargs):
        policy=original(self,*args,**kwargs);freeze_mean(policy.actor);return policy
    PPOTrainer.create_policy=create_policy
    TrainMazeImitation._original_update_batch=variance_update
    TrainMazeImitation.bc_module.demo_to_buffer=late_demo_to_buffer

if __name__=='__main__':
    install_variance_training();install();TrainMazeImitation.main()
