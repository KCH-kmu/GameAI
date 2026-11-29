"""Connection checks only: no optimizer is permitted to update any weight."""
import json,hashlib,copy
from pathlib import Path
import torch,numpy as np,onnx
from onnx.reference import ReferenceEvaluator
from bridge25 import BridgePolicy,BridgeTrainer,register
from mlagents.trainers.settings import NetworkSettings,TrainerSettings,RewardSignalType,RewardSignalSettings,GAILSettings
from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer,PPOSettings
from mlagents.trainers.demo_loader import demo_to_buffer
from mlagents.trainers.torch_entities.model_serialization import ModelSerializer
from mlagents.trainers.buffer import BufferKey,RewardSignalUtil
from mlagents.trainers.trajectory import ObsUtil
from mlagents_envs.base_env import DecisionSteps

torch.set_num_threads(2);torch.manual_seed(25);np.random.seed(25)
out=Path('Diagnostics/Bridge25');out.mkdir(exist_ok=True)
register()
spec,buf=demo_to_buffer('TrainingData/AutoWeighted11',1)
settings=TrainerSettings(trainer_type='bridge25ppo',hyperparameters=PPOSettings(batch_size=128,buffer_size=1024,learning_rate=1e-5),network_settings=NetworkSettings(normalize=False,hidden_units=128,num_layers=2),reward_signals={RewardSignalType.EXTRINSIC:RewardSignalSettings(strength=1.),RewardSignalType.GAIL:GAILSettings(strength=.05,demo_path='TrainingData/AutoWeighted11')},max_steps=20000)
trainer=BridgeTrainer('PushBall',100,settings,False,False,25,str(out/'trainer'))
policy=trainer.create_policy(None,spec);trainer.policy=policy
optimizer=trainer.create_optimizer()
actor=policy.actor; actor.deterministic_rollout=True
saved={k:v.clone() for k,v in actor.state_dict().items()}
modules=[actor,optimizer.critic,optimizer.reward_signals['gail']._discriminator_network]
weights=[{k:v.clone() for k,v in m.state_dict().items()} for m in modules]
ModelSerializer(policy).export_policy_model('Assets/Models/Class20Bridge25')
onnx.checker.check_model(onnx.load('Assets/Models/Class20Bridge25.onnx'))
old=ReferenceEvaluator(onnx.load('Assets/Models/Class20PushImprove23B_28.onnx'))
new=ReferenceEvaluator(onnx.load('Assets/Models/Class20Bridge25.onnx'))
x=np.load('TrainingData/WideBC19/MixedCorrected.npz')['observations'][::7][:1024].astype('float32')
errors=[]
for bit in [0,1]:
 mem=np.full((len(x),1,1),bit,dtype=np.float32)
 feed={'obs_0':x,'recurrent_in':mem}
 ref=old.run(['deterministic_continuous_actions','recurrent_out'],feed)
 actual=new.run(['deterministic_continuous_actions','recurrent_out'],feed)
 with torch.no_grad():raw,stats,memory=actor.get_action_and_stats([torch.tensor(x)],memories=torch.tensor(mem).transpose(0,1))
 err=float(np.max(np.abs(stats['env_action'].continuous-ref[0])))
 assert err<2e-5 and np.array_equal(memory.transpose(0,1).numpy(),ref[1])
 assert np.max(np.abs(actual[0]-ref[0]))<2e-5 and np.array_equal(actual[1],ref[1])
 errors.append({'input_memory':bit,'samples':len(x),'python_vs_original_max_error':err,'export_vs_original_max_error':float(np.max(np.abs(actual[0]-ref[0]))),'memory_equal':True})
# Per-agent state retention, shuffled agent IDs, reset, and intermediate angles.
ids=np.array([11,22],dtype=np.int32)
def obs(angle):
 r=np.radians(angle);return np.array([0,0,np.cos(r)/5,np.sin(r)/5,1,0,0,0,0,0],np.float32)
replay=[]
for angles in [[0,40],[20,20]]:
 z=np.stack([obs(v) for v in angles]); ds=DecisionSteps([z],np.zeros(2,np.float32),ids,None,np.zeros(2,np.int32),np.zeros(2,np.float32))
 ai=policy.get_action(ds);replay.append(ai.outputs['memory_out'].flatten().tolist())
assert replay==[[1.,0.],[1.,0.]]
shuffled=DecisionSteps([z],np.zeros(2,np.float32),ids[::-1].copy(),None,np.zeros(2,np.int32),np.zeros(2,np.float32))
assert policy.get_action(shuffled).outputs['memory_out'].flatten().tolist()==[0.,1.]
policy.remove_memories(['agent_0-11','agent_0-22'])
assert not policy.memory_dict and not policy.previous_memory_dict
ai=policy.get_action(ds);assert ai.outputs['memory_out'].flatten().tolist()==[0.,0.]
# Genuine PPO/GAIL loss and gradient plumbing, with optimizer.step replaced by no-op.
batch=buf.sample_mini_batch(128,1);xx=torch.tensor(np.array(ObsUtil.from_buffer(batch,1)[0]))
mem=torch.randint(0,2,(1,128,1)).float();actor.deterministic_rollout=False
with torch.no_grad():actions,stats,_=actor.get_action_and_stats([xx],memories=mem)
def put(key,values):batch[key].clear();batch[key].extend(values)
put(BufferKey.CONTINUOUS_ACTION,actions.continuous_tensor.numpy())
put(BufferKey.CONTINUOUS_LOG_PROBS,stats['log_probs'].continuous_tensor.numpy())
put(BufferKey.MEMORY,mem[0].numpy());put(BufferKey.ACTION_MASK,np.ones((128,0),np.float32));put(BufferKey.MASKS,np.ones(128,np.float32))
values,_,cm=optimizer.get_trajectory_value_estimates(batch,[xx[-1].numpy()],True,'verify')
put(BufferKey.CRITIC_MEMORY,cm)
gail=optimizer.reward_signals['gail'];reward=gail.evaluate(batch)
assert np.isfinite(reward).all()
adv=(reward-reward.mean())/(reward.std()+1e-6)
put(BufferKey.ADVANTAGES,adv)
for name in optimizer.reward_signals:put(RewardSignalUtil.returns_key(name),values[name]+(.05*reward if name=='gail' else 0))
skipped=[]
optimizer.optimizer.step=lambda *a,**k:skipped.append('ppo')
gail.optimizer.step=lambda *a,**k:skipped.append('gail')
ppo_stats=optimizer.update(batch,128)
grads={name:sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None) for name,module in [('approach',actor.core.approach),('push',actor.core.push)]}
assert all(v>0 and np.isfinite(v) for v in grads.values())
gail_stats=gail.update(batch)
assert skipped==['ppo','gail']
assert all(all(torch.equal(m.state_dict()[k],v) for k,v in ws.items()) for m,ws in zip(modules,weights))
# Policy checkpoint round trip, including gate buffers and trainable Gaussian scale.
torch.save({'Policy':actor.state_dict(),'global_step':policy.global_step.state_dict()},out/'initial_checkpoint.pt')
clone=BridgePolicy(25,spec,settings.network_settings);clone.actor.load_state_dict(torch.load(out/'initial_checkpoint.pt',weights_only=False)['Policy'])
assert all(torch.equal(v,clone.actor.state_dict()[k]) for k,v in saved.items())
originals=json.loads(Path('Preserved/BeforeBridge25/hashes.json').read_text(encoding='utf-8-sig'))
unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()==h for p,h in originals.items());assert unchanged
report={'reconstruction':errors,'state_sequence':replay,'episode_memory_reset':True,'trainer_class':type(trainer).__name__,'optimizer_class':type(optimizer).__name__,'reward_streams':list(optimizer.reward_signals),'demo_buffer_steps':gail._demo_buffer.num_experiences,'ppo_loss':ppo_stats,'gail_loss':{k:float(v) for k,v in gail_stats.items()},'gail_derived_advantage_branch_gradient_l1':grads,'actual_optimizer_steps':0,'all_policy_critic_discriminator_weights_unchanged':True,'checkpoint_round_trip':True,'originals_unchanged':unchanged,'note':'Synthetic minibatch plumbing test, not on-policy training or proof of learning quality. Deterministic mean is used for equivalence; future stochastic exploration is not behavior-identical.'}
(out/'connection.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
