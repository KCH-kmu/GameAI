import math,json
from pathlib import Path
import torch,numpy as np,onnx
from onnx.reference import ReferenceEvaluator
from split20_train import ApproachNet,baseline,canonical
from mlagents.trainers.torch_entities.model_serialization import exporting_to_onnx
class HysteresisActor(torch.nn.Module):
 def __init__(self,approach,base,exit_angle):
  super().__init__();self.approach=approach;self.base=base;self.exit_cos=math.cos(math.radians(exit_angle))
  self.register_buffer('version',torch.tensor([3.]));self.register_buffer('memory',torch.tensor([1.]));self.register_buffer('actionshape',torch.tensor([2.]))
 def forward(self,obs,mem):
  z,d,s=canonical(obs);uv=self.approach(z);approach=torch.clamp(uv[:,0:1]*d+uv[:,1:2]*s,-1,1)
  enc,_=self.base.network_body([obs]);raw=self.base.action_model._get_dists(enc,None).continuous.deterministic_sample();push=torch.clamp(raw,-3,3)/3
  dist=torch.sqrt((z[:,:2]**2).sum(1,keepdim=True)+1e-8);cos=-z[:,0:1]/dist
  enter=(dist<1.5)&(cos>math.cos(math.radians(10)));keep=(mem[:,0,:]>.5)&(cos>self.exit_cos)
  gate=enter|keep;act=torch.where(gate,push,approach);memory=gate.float().unsqueeze(1)
  return self.version,self.memory,act,self.actionshape,act,memory

def test_observation(angle,distance=1.35):
 x=np.zeros((1,10),np.float32);a=math.radians(angle);x[0,2:4]=[distance*math.cos(a)/5,-distance*math.sin(a)/5];x[0,4]=.6;return x
if __name__=='__main__':
 torch.set_num_threads(4);net=ApproachNet();net.load_state_dict(torch.load('Overnight20/approach20.pt',weights_only=False)['state']);net.eval();base=baseline();reports=[]
 for angle in [25,30]:
  name=f'Hysteresis22_{angle}';model=HysteresisActor(net,base,angle).eval();path='Assets/Models/Class20'+name+'.onnx'
  with exporting_to_onnx():
   torch.onnx.export(model,(torch.ones(1,10)*.1,torch.zeros(1,1,1)),path,opset_version=13,input_names=['obs_0','recurrent_in'],output_names=['version_number','memory_size','continuous_actions','continuous_action_output_shape','deterministic_continuous_actions','recurrent_out'],dynamic_axes={k:{0:'batch'} for k in ['obs_0','recurrent_in','continuous_actions','deterministic_continuous_actions','recurrent_out']})
  onnx.checker.check_model(onnx.load(path));sess=ReferenceEvaluator(onnx.load(path));rng=np.random.default_rng(22);x=rng.normal(size=(32,10)).astype('float32');mem=rng.integers(0,2,(32,1,1)).astype('float32')
  with torch.no_grad():ref=model(torch.tensor(x),torch.tensor(mem))
  actual=sess.run(['deterministic_continuous_actions','recurrent_out'],{'obs_0':x,'recurrent_in':mem});error=float(np.max(np.abs(ref[2].numpy()-actual[0])));assert error<2e-5;assert np.array_equal(ref[-1].numpy(),actual[1])
  memory=np.zeros((1,1,1),np.float32);states=[]
  for a in [5,20,26,31,20,5]:
   _,memory=sess.run(['deterministic_continuous_actions','recurrent_out'],{'obs_0':test_observation(a),'recurrent_in':memory});states.append(int(memory.item()))
  expected=[1,1,0,0,0,1] if angle==25 else [1,1,1,0,0,1];assert states==expected,(states,expected)
  reset=sess.run(['recurrent_out'],{'obs_0':test_observation(20),'recurrent_in':np.zeros((1,1,1),np.float32)})[0];assert reset.item()==0
  reports.append({'model':name,'onnx_error':error,'sequence_angles':[5,20,26,31,20,5],'states':states,'reset_passed':True})
 root=Path('Diagnostics/Hysteresis22');root.mkdir(exist_ok=True);(root/'export-validation.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports,indent=2))
