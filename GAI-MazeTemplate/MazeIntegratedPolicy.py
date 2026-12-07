"""Identity-initialized learned direction/speed residual. No route or spawn input."""
import torch
from torch import nn
from MazeLocalRecoveryModel import build_rest,RestHistoryBody,export_policy
BASE='results/MazeHumanGrowth100k/MazePurePolicy/MazePurePolicy-80000.pt'
FIT='Diagnostics/Human80kRepair/late-recovery-fit.pt'
class TrainRestBody(RestHistoryBody):
    def update_normalization(self,buffer):self.base.update_normalization(buffer)
    def copy_normalization(self,other):self.base.copy_normalization(other.base)
class IntegratedMean(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base;self.in_features=base.in_features;self.out_features=2
        self.correction=nn.Sequential(nn.Linear(self.in_features,64),nn.Tanh(),nn.Linear(64,2))
        nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)
    def forward(self,x):return self.base(x)+.9*torch.tanh(self.correction(torch.tanh(x)))
def make_policy(state=None):
    base=torch.load(BASE,map_location='cpu',weights_only=False)['Policy'];fit=torch.load(FIT,map_location='cpu',weights_only=False)
    p=build_rest(base,fit);p.actor.network_body=TrainRestBody(p.actor.network_body.base)
    p.actor.action_model._continuous_distribution.mu=IntegratedMean(p.actor.action_model._continuous_distribution.mu)
    for name,v in p.actor.named_parameters():v.requires_grad_('.correction.' in name)
    if state is not None:p.actor.load_state_dict(state,strict=True)
    return p
def export(state,path):export_policy(make_policy(state),path)
