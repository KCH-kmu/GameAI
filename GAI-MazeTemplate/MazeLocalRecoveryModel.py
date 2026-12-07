"""Supervised local residual in frozen policy features; no runtime route/teacher/spawn input.

Centers/radii/coefficients are learned from reachable recovery observations.
Compact support leaves the frozen 80k policy exactly unchanged outside those features.
Physical paired rollout gates are still required; training anchors are not proof of safety.
"""
import torch,onnx
from torch import nn
from MazeMemoryModel import policy
from mlagents.trainers.torch_entities.model_serialization import ModelSerializer

class LocalMean(nn.Linear):
    def __init__(self,base,centers,radii,coefficients,scale=1.):
        super().__init__(base.in_features,base.out_features)
        with torch.no_grad():self.weight.copy_(base.weight);self.bias.copy_(base.bias)
        self.register_buffer('centers',centers);self.register_buffer('radii_squared',radii.square())
        self.register_buffer('coefficients',coefficients);self.register_buffer('scale',torch.tensor(float(scale)))
    def basis(self,x):
        distance=(x.unsqueeze(1)-self.centers.unsqueeze(0)).square().sum(-1)
        activation=torch.relu(1-distance/self.radii_squared).square()
        return activation/torch.clamp(activation.sum(-1,keepdim=True),min=1.)
    def forward(self,x):
        width=getattr(self,'base_width',self.in_features)
        return nn.functional.linear(x[:,:width],self.weight[:,:width],self.bias)+self.scale*(self.basis(x)@self.coefficients)

def build(base,data,scale=1.):
    p=policy();p.actor.load_state_dict(base)
    d=p.actor.action_model._continuous_distribution
    d.mu=LocalMean(d.mu,data['centers'],data['radii'],data['coefficients'],scale)
    for v in p.actor.parameters():v.requires_grad_(False)
    return p

def export_policy(p,path):
    ModelSerializer(p).export_policy_model(str(path))
    m=onnx.load(str(path)+'.onnx')
    div=next(n for n in m.graph.node if 'deterministic_continuous_actions' in n.output)
    clip=next(n for n in m.graph.node if div.input[0] in n.output);assert clip.op_type=='Clip'
    div.input[0]=clip.input[0];onnx.checker.check_model(m);onnx.save(m,str(path)+'.onnx')

class MotionBody(nn.Module):
    def __init__(self,body):
        super().__init__();self.base=body
        self.register_buffer('motion_indices',torch.tensor([4,5,64,65,123,124],dtype=torch.long))
        self.register_buffer('motion_scale',torch.tensor([8.,8.,40.,40.,4.,4.]))
    @property
    def memory_size(self):return self.base.memory_size
    def forward(self,inputs,memories=None,sequence_length=1):
        x,m=self.base(inputs,memories=memories,sequence_length=sequence_length)
        return torch.cat([x,inputs[1].index_select(1,self.motion_indices)*self.motion_scale],dim=1),m

class RestHistoryBody(MotionBody):
    def __init__(self,body):
        super().__init__(body)
        self.motion_indices=torch.tensor([4,5,64,65,123,124,180,181,237,238],dtype=torch.long)
        self.motion_scale=torch.tensor([8.,8.,40.,40.,8.,8.,16.,16.,24.,24.])

def motion_policy(base):
    p=policy();p.actor.load_state_dict(base)
    p.actor.network_body=MotionBody(p.actor.network_body)
    d=p.actor.action_model._continuous_distribution;old=d.mu;expanded=nn.Linear(old.in_features+6,old.out_features)
    with torch.no_grad():expanded.weight.zero_();expanded.weight[:,:old.in_features]=old.weight;expanded.bias.copy_(old.bias)
    d.mu=expanded
    return p

def build_motion(base,data,scale=1.):
    p=motion_policy(base);d=p.actor.action_model._continuous_distribution
    d.mu=LocalMean(d.mu,data['centers'],data['radii'],data['coefficients'],scale)
    for v in p.actor.parameters():v.requires_grad_(False)
    return p

def rest_policy(base):
    p=policy();p.actor.load_state_dict(base)
    p.actor.network_body=RestHistoryBody(p.actor.network_body)
    d=p.actor.action_model._continuous_distribution;old=d.mu;expanded=nn.Linear(old.in_features+10,old.out_features)
    with torch.no_grad():expanded.weight.zero_();expanded.weight[:,:old.in_features]=old.weight;expanded.bias.copy_(old.bias)
    d.mu=expanded
    return p

def build_rest(base,data,scale=1.):
    p=rest_policy(base);d=p.actor.action_model._continuous_distribution
    d.mu=LocalMean(d.mu,data['centers'],data['radii'],data['coefficients'],scale);d.mu.base_width=256
    for v in p.actor.parameters():v.requires_grad_(False)
    return p

class RestActionHistoryBody(MotionBody):
    def __init__(self,body):
        super().__init__(body)
        self.motion_indices=torch.tensor([4,5,64,65,123,124,180,181,237,238,62,63,119,120,176,177,233,234],dtype=torch.long)
        self.motion_scale=torch.tensor([8.,8.,40.,40.,8.,8.,16.,16.,24.,24.,12.,12.,12.,12.,12.,12.,12.,12.])

def history_policy(base):
    p=policy();p.actor.load_state_dict(base)
    p.actor.network_body=RestActionHistoryBody(p.actor.network_body)
    d=p.actor.action_model._continuous_distribution;old=d.mu;expanded=nn.Linear(old.in_features+18,old.out_features)
    with torch.no_grad():expanded.weight.zero_();expanded.weight[:,:old.in_features]=old.weight;expanded.bias.copy_(old.bias)
    d.mu=expanded
    return p

def build_history(base,data,scale=1.):
    p=history_policy(base);d=p.actor.action_model._continuous_distribution
    d.mu=LocalMean(d.mu,data['centers'],data['radii'],data['coefficients'],scale);d.mu.base_width=256
    for v in p.actor.parameters():v.requires_grad_(False)
    return p
