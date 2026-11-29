import json,hashlib
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
from bc_corrected16.pipeline import corrected_buffer,internal_targets,corrected_loss,install
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.settings import NetworkSettings,BehavioralCloningSettings
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.torch_entities.networks import SimpleActor
import mlagents.trainers.demo_loader as original_loader
from mlagents.trainers.buffer import BufferKey
spec,buffer=corrected_buffer('TrainingData/CorrectedBC16/CCWEmphasisActions.npz',1)
y=torch.tensor(np.asarray(buffer[BufferKey.CONTINUOUS_ACTION]))
x=internal_targets(y,True)
roundtrip=torch.clamp(x,-3,3)/3
assert torch.max(torch.abs(roundtrip-y))<1e-7
fake=SimpleNamespace(policy=SimpleNamespace(behavior_spec=spec,actor=SimpleNamespace(action_model=SimpleNamespace(clip_action=True))))
expert=AgentAction(y,None)
assert corrected_loss(fake,AgentAction(x,None),None,expert).item()==0
wrong=corrected_loss(fake,expert,None,expert).item();assert wrong>0
saturated=torch.full((1,2),4.5,requires_grad=True)
corrected_loss(fake,AgentAction(saturated,None),None,AgentAction(torch.zeros((1,2)),None)).backward();assert saturated.grad.abs().min()>0
loader=original_loader.demo_to_buffer
install();assert original_loader.demo_to_buffer is loader
from mlagents.trainers.torch_entities.components.bc.module import BCModule
policy=TorchPolicy(16,spec,NetworkSettings(normalize=True,hidden_units=128,num_layers=2),SimpleActor,{})
policy.actor.load_state_dict(torch.load('Preserved/BeforeActionBC15/checkpoint.pt',map_location='cpu',weights_only=False)['Policy'])
bc=BCModule(policy,BehavioralCloningSettings(demo_path='TrainingData/CorrectedBC16/CCWEmphasisActions.npz',strength=.1,steps=100000,batch_size=256,num_epoch=1),5e-5,512,3)
before={k:v.clone() for k,v in policy.actor.state_dict().items()}
# Forward/backward integration only. Explicitly disable optimizer mutation.
bc.optimizer.step=lambda *a,**k:None
batch_result=bc._update_batch(bc.demonstration_buffer.make_mini_batch(0,256),256)
assert all(torch.equal(v,before[k]) for k,v in policy.actor.state_dict().items())
assert all(torch.isfinite(p.grad).all() for p in policy.actor.parameters() if p.grad is not None)
report=dict(buffer_pairs=buffer.num_experiences,roundtrip_max_error=float(torch.max(torch.abs(roundtrip-y))),correct_target_loss=0,uncorrected_target_loss=wrong,saturated_prediction_gradient=saturated.grad.tolist(),bc_batch_integration_loss=float(batch_result['loss']),gradients_finite=True,model_parameters_unchanged=True,optimizer_steps=0,gail_loader_unchanged=True)
Path('Diagnostics/CorrectedBC16/unit_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
