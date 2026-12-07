from types import SimpleNamespace
import torch,onnx
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.torch_entities.model_serialization import ModelSerializer
from MazeAlignedDemonstrations import aligned_demo_to_buffer
def specification():
    s,_=aligned_demo_to_buffer('Demonstrations/OrbitSuccess/OrbitS04V08.demo',1)
    return s._replace(observation_specs=[s.observation_specs[0],s.observation_specs[1]._replace(shape=(242,))])
def policy():return PPOTrainer.create_policy(SimpleNamespace(trainer_settings=SimpleNamespace(init_path=None,network_settings=NetworkSettings(hidden_units=256,num_layers=2)),shared_critic=False,seed=297),None,specification())
def expand(state):
    result={k:v.clone() for k,v in state.items()};key='network_body._body_endoder.seq_layers.0.weight'
    if result[key].shape[1]==264:
        w=torch.zeros((256,492),dtype=result[key].dtype);w[:,:264]=result[key];result[key]=w
    assert result[key].shape==(256,492);return result
def export(state,path):
    p=policy();p.actor.load_state_dict(state,strict=True);ModelSerializer(p).export_policy_model(path)
    m=onnx.load(path+'.onnx');div=next(n for n in m.graph.node if 'deterministic_continuous_actions' in n.output);clip=next(n for n in m.graph.node if div.input[0] in n.output)
    assert clip.op_type=='Clip';div.input[0]=clip.input[0];onnx.checker.check_model(m);onnx.save(m,path+'.onnx')
    return (p.actor.action_model._continuous_distribution.log_sigma.detach().exp()/3).flatten().tolist()
