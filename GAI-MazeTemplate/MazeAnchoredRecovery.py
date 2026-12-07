"""Function-preserving residual: trainable network minus its frozen initial copy."""
from copy import deepcopy
import torch
from torch import nn
import MazeProtectedRecovery as protected

class AnchoredResidualMean(nn.Linear):
    def __init__(self,base):
        super().__init__(base.in_features,base.out_features)
        with torch.no_grad():self.weight.copy_(base.weight);self.bias.copy_(base.bias)
        self.recovery_head=nn.Sequential(nn.Linear(base.in_features,32),nn.Tanh(),nn.Linear(32,2))
        self.recovery_origin=deepcopy(self.recovery_head).requires_grad_(False)
    def forward(self,x):
        correction=self.recovery_head(x)-self.recovery_origin(x)
        return nn.functional.linear(x,self.weight,self.bias)+3*correction
    def reset_reference(self):
        self.recovery_head.load_state_dict(self.recovery_origin.state_dict(),strict=True)

def add_anchored_head(actor):
    d=actor.action_model._continuous_distribution;d.mu=AnchoredResidualMean(d.mu)
    for n,p in actor.named_parameters():p.requires_grad_('.recovery_head.' in n)

def install():
    protected.add_joint_head=add_anchored_head
    protected.constrained_recovery_direction=lambda balanced,segments,focus: protected.linear_program_recovery_direction(balanced,segments,focus,guard_fraction=.1)[0]
    protected.install()
