"""Separated learned approach + frozen baseline push, project-local experiment.
No analytic controller supplies actions at inference: goal-relative MLP predicts approach forces.
A geometric gate selects the learned approach or the frozen learned push branch.
"""
import json,math,copy,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.torch_entities.networks import SimpleActor
from mlagents.trainers.torch_entities.model_serialization import exporting_to_onnx
from bc_corrected16.pipeline import corrected_buffer

def canonical(obs):
    goal=obs[:,4:6]*5
    direction=goal/torch.sqrt((goal*goal).sum(1,keepdim=True)+1e-8)
    side=torch.cat([-direction[:,1:2],direction[:,0:1]],1)
    vals=[]
    for v in [-obs[:,2:4]*5,obs[:,6:8]*5,obs[:,8:10]*5]:
        vals += [(v*direction).sum(1,keepdim=True),(v*side).sum(1,keepdim=True)]
    return torch.cat(vals,1),direction,side

class ApproachNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(6,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
        self.register_buffer('mirror',torch.tensor([[1.,-1.,1.,-1.,1.,-1.]]));self.register_buffer('outmirror',torch.tensor([[1.,-1.]]))
    def forward(self,z):
        return (self.net(z)+self.net(z*self.mirror)*self.outmirror)*.5

class SplitActor(nn.Module):
    def __init__(self,approach,baseline,angle=10.,radius=1.5):
        super().__init__();self.approach=approach;self.baseline=baseline;self.cos=math.cos(math.radians(angle));self.radius=radius
        self.register_buffer('version',torch.tensor([3.]));self.register_buffer('memory',torch.tensor([0.]));self.register_buffer('actionshape',torch.tensor([2.]))
    def forward(self,obs):
        z,d,s=canonical(obs);uv=self.approach(z);approach=torch.clamp(uv[:,0:1]*d+uv[:,1:2]*s,-1,1)
        enc,_=self.baseline.network_body([obs]);raw=self.baseline.action_model._get_dists(enc,None).continuous.deterministic_sample();push=torch.clamp(raw,-3,3)/3
        dist=torch.sqrt((z[:,:2]**2).sum(1,keepdim=True)+1e-8)
        use_push=(dist<self.radius)&((-z[:,0:1]/dist)>self.cos)
        act=torch.where(use_push,push,approach)
        return self.version,self.memory,act,self.actionshape,act

def baseline():
    spec,_=corrected_buffer('TrainingData/WideBC19/MixedCorrected.npz',1)
    p=TorchPolicy(16,spec,NetworkSettings(normalize=True,hidden_units=128,num_layers=2),SimpleActor,{})
    p.actor.load_state_dict(torch.load('Preserved/BeforeSplit20/checkpoint.pt',map_location='cpu',weights_only=False)['Policy']);p.actor.eval()
    for param in p.actor.parameters():param.requires_grad_(False)
    return p.actor

def export(net,base,name,angle,radius):
    model=SplitActor(net,base,angle,radius).eval();path='Assets/Models/Class20'+name+'.onnx'
    with exporting_to_onnx():
        torch.onnx.export(model,torch.ones(1,10)*.1,path,opset_version=13,input_names=['obs_0'],output_names=['version_number','memory_size','continuous_actions','continuous_action_output_shape','deterministic_continuous_actions'],dynamic_axes={'obs_0':{0:'batch'},'continuous_actions':{0:'batch'},'deterministic_continuous_actions':{0:'batch'}})
    import onnx
    from onnx.reference import ReferenceEvaluator
    onnx.checker.check_model(onnx.load(path));sess=ReferenceEvaluator(onnx.load(path));x=np.random.default_rng(21).normal(size=(32,10)).astype('float32');x[:,4:6]+=.3
    with torch.no_grad():ref=model(torch.tensor(x))[2].numpy()
    pred=sess.run(['deterministic_continuous_actions'],{'obs_0':x})[0];assert np.max(np.abs(ref-pred))<2e-5
    return {'model':name,'angle':angle,'radius':radius,'onnx_max_error':float(np.max(np.abs(ref-pred)))}

if __name__=='__main__':
    torch.set_num_threads(4);torch.manual_seed(20261125);np.random.seed(20261125)
    root=Path('Overnight20');root.mkdir(exist_ok=True)
    data=np.load('TrainingData/WideBC19/MixedCorrected.npz');x=torch.tensor(data['observations']);y=torch.tensor(data['environment_actions']);ids=data['episode_ids'];indices=data['record_indices']
    z,d,s=canonical(x);target=torch.cat([(y*d).sum(1,keepdim=True),(y*s).sum(1,keepdim=True)],1)
    approach=np.zeros(len(x),bool)
    for eid in np.unique(ids):
        ix=np.flatnonzero(ids==eid);r=z[ix,:2].norm(dim=1);cos=-z[ix,0]/r
        ready=np.flatnonzero(((r<1.46)&(cos>math.cos(math.radians(5)))).numpy())
        cutoff=indices[ix[ready[0]]] if len(ready) else 100000
        approach[ix]=indices[ix]<cutoff
    valid=approach & ((ids%5)==0);train=approach & ~valid
    net=ApproachNet();opt=torch.optim.Adam(net.parameters(),lr=.001)
    trainix=np.flatnonzero(train);validix=np.flatnonzero(valid);history=[]
    best=1e9;beststate=None
    for epoch in range(401):
        if epoch:
            for ix in np.array_split(np.random.permutation(trainix),max(1,len(trainix)//256)):
                pred=net(z[ix]);loss=((pred-target[ix])**2).mean();opt.zero_grad();loss.backward();opt.step()
        if epoch%20==0:
            with torch.no_grad():tr=((net(z[trainix])-target[trainix])**2).mean().item();va=((net(z[validix])-target[validix])**2).mean().item()
            history.append({'epoch':epoch,'train_mse':tr,'holdout_mse':va});print(history[-1],flush=True)
            if va<best:best=va;beststate=copy.deepcopy(net.state_dict())
    net.load_state_dict(beststate);torch.save({'state':beststate,'history':history},root/'approach20.pt');base=baseline()
    exports=[export(net,base,'Split20Gate10',10,1.5),export(net,base,'Split20Gate20',20,1.6)]
    with torch.no_grad():sym=(net(z[:1000]*net.mirror)-net(z[:1000])*net.outmirror).abs().max().item()
    report={'train_pairs':int(train.sum()),'holdout_pairs':int(valid.sum()),'approach_pairs':int(approach.sum()),'history':history,'best_holdout_mse':best,'symmetry_max_error':sym,'exports':exports,'push_branch':'frozen FailureRecovery12; no optimizer applied','approach':'separate supervised mean regression, mirrored goal-relative learned MLP; no hand-coded force controller','gate':'stateless geometric alignment/distance gate; not an end-to-end PPO/GAIL-only policy'}
    (root/'split20-training.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
