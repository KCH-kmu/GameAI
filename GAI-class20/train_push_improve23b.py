import math,json,copy
from pathlib import Path
import torch,numpy as np,onnx
from onnx.reference import ReferenceEvaluator
from split20_train import ApproachNet,canonical
from mlagents.trainers.torch_entities.model_serialization import exporting_to_onnx
class PushActor23(torch.nn.Module):
 def __init__(self,approach,push):
  super().__init__();self.approach=approach;self.push=push
  self.register_buffer('version',torch.tensor([3.]));self.register_buffer('memory',torch.tensor([1.]));self.register_buffer('actionshape',torch.tensor([2.]))
 def forward(self,obs,mem):
  z,d,s=canonical(obs);ua=self.approach(z);up=self.push(z)
  approach=torch.clamp(ua[:,0:1]*d+ua[:,1:2]*s,-1,1);push=torch.clamp(up[:,0:1]*d+up[:,1:2]*s,-1,1)
  dist=torch.sqrt((z[:,:2]**2).sum(1,keepdim=True)+1e-8);cos=-z[:,0:1]/dist
  gate=((dist<1.5)&(cos>math.cos(math.radians(10))))|((mem[:,0,:]>.5)&(cos>math.cos(math.radians(25))))
  act=torch.where(gate,push,approach)
  return self.version,self.memory,act,self.actionshape,act,gate.float().unsqueeze(1)
def teacher(z,speed):
 desired=torch.stack([-3*(z[:,0]+1)+(2.0 if speed==2.4 else 2.4)+.3*z[:,4],-3*z[:,1]-.3*z[:,5]],1)
 desired=desired*torch.clamp(speed/torch.sqrt((desired**2).sum(1,keepdim=True)+1e-8),max=1.)
 force=(desired-z[:,2:4])*.5
 return force*torch.clamp(1/torch.sqrt((force**2).sum(1,keepdim=True)+1e-8),max=1.)
def export23(model,name):
 path='Assets/Models/Class20'+name+'.onnx'
 with exporting_to_onnx():
  torch.onnx.export(model,(torch.ones(1,10)*.1,torch.zeros(1,1,1)),path,opset_version=13,input_names=['obs_0','recurrent_in'],output_names=['version_number','memory_size','continuous_actions','continuous_action_output_shape','deterministic_continuous_actions','recurrent_out'],dynamic_axes={k:{0:'batch'} for k in ['obs_0','recurrent_in','continuous_actions','deterministic_continuous_actions','recurrent_out']})
 onnx.checker.check_model(onnx.load(path));sess=ReferenceEvaluator(onnx.load(path));rng=np.random.default_rng(23);x=rng.normal(size=(32,10)).astype('float32');mem=rng.integers(0,2,(32,1,1)).astype('float32')
 with torch.no_grad():expected=model(torch.tensor(x),torch.tensor(mem))
 actual=sess.run(['deterministic_continuous_actions','recurrent_out'],{'obs_0':x,'recurrent_in':mem});err=float(np.abs(expected[2].numpy()-actual[0]).max());assert err<2e-5;assert np.array_equal(expected[-1].numpy(),actual[1]);return err
if __name__=='__main__':
 torch.set_num_threads(4);torch.manual_seed(23);rng=np.random.default_rng(23);root=Path('TrainingData/PushImprove23B');root.mkdir(exist_ok=True)
 n=24000;r=rng.uniform(.9,2.1,n);a=rng.uniform(-40,40,n)*np.pi/180;z=np.column_stack([-r*np.cos(a),r*np.sin(a),rng.uniform(-.5,2.5,n),rng.uniform(-1.5,1.5,n),rng.uniform(-.2,2,n),rng.uniform(-1,1,n)]).astype('float32');z=torch.tensor(z);tr=np.arange(20000);va=np.arange(20000,n)
 approach=ApproachNet();approach.load_state_dict(torch.load('Overnight20/approach20.pt',weights_only=False)['state']);approach.eval();reports=[]
 for speed,name in [(2.4,'PushImprove23B_24'),(2.8,'PushImprove23B_28')]:
  y=teacher(z,speed);np.savez(root/(name+'.npz'),canonical_observations=z.numpy(),expert_environment_forces=y.numpy(),train_indices=tr,validation_indices=va)
  torch.manual_seed(23);net=ApproachNet();opt=torch.optim.Adam(net.parameters(),lr=.001);best=1e9;state=None;history=[]
  for epoch in range(181):
   if epoch:
    for ix in np.array_split(rng.permutation(tr),40):
     loss=((net(z[ix])-y[ix])**2).mean();opt.zero_grad();loss.backward();opt.step()
   if epoch%20==0:
    with torch.no_grad():val=((net(z[va])-y[va])**2).mean().item()
    history.append({'epoch':epoch,'validation_mse':val});print(name,history[-1],flush=True)
    if val<best:best=val;state=copy.deepcopy(net.state_dict())
  net.load_state_dict(state);net.eval();torch.save({'state':state,'history':history,'teacher_speed':speed},root/(name+'.pt'))
  err=export23(PushActor23(approach,net).eval(),name);reports.append({'name':name,'teacher_speed':speed,'validation_mse':best,'onnx_error':err,'history':history})
 report={'source':'OFFLINE_SYNTHETIC_STATE_EXPERT_LABELS, not recorded .demo or human demonstrations','teacher':'goal-frame stable pushing servo based on existing scripted expert, speed caps2.4/2.8, forward feed2.0/2.4; force vector bounded norm1, mass1 force10','samples':24000,'train':20000,'validation':4000,'eval_traces_used_as_training':False,'inference':'learned approach and learned push networks; unchanged25deg memory gate; analytic teacher NOT run at inference','reports':reports};(root/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
