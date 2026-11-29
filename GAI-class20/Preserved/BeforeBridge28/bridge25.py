"""Project-local PPO adapter. Importing never starts training or changes weights.

The one-bit hysteresis is an observed deterministic state, NOT an LSTM.
Each PPO sample retains its input bit; sequence_length must remain one.
Training memory is [1,batch,1], exported Unity memory is [batch,1,1].
"""
import math
import torch
from split20_train import ApproachNet
from train_push_improve23b import PushActor23
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.ppo.optimizer_torch import PPOSettings
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.torch_entities.action_log_probs import ActionLogProbs
from mlagents.trainers.torch_entities.distributions import GaussianDistInstance


class BridgeActor(torch.nn.Module):
    def __init__(self, observation_specs, network_settings, action_spec, **kwargs):
        super().__init__()
        assert len(observation_specs)==1 and observation_specs[0].shape==(10,)
        assert action_spec.continuous_size==2 and action_spec.discrete_size==0
        assert not network_settings.normalize and network_settings.memory is None
        a,p=ApproachNet(),ApproachNet()
        a.load_state_dict(torch.load('Preserved/BeforeBridge25/approach20.pt',weights_only=False)['state'])
        p.load_state_dict(torch.load('Preserved/BeforeBridge25/PushImprove23B_28.pt',weights_only=False)['state'])
        self.core=PushActor23(a,p)
        # Raw ML-Agents Gaussian actions are clipped to +/-3 then divided by3.
        self.log_std=torch.nn.Parameter(torch.tensor([math.log(.06)]))
        self.deterministic_rollout=False

    @property
    def memory_size(self): return 1

    def update_normalization(self, buffer): pass  # canonical coordinates already scaled

    def distribution(self, inputs, memories, sequence_length=1):
        if sequence_length!=1: raise ValueError('Hysteresis requires per-sample input memory')
        x=inputs[0]
        if memories is None: memories=x.new_zeros((1,x.shape[0],1))
        out=self.core(x,memories.transpose(0,1))
        mean=3*out[2]
        std=torch.exp(torch.clamp(self.log_std,-8.,0.)).expand_as(mean)
        return GaussianDistInstance(mean,std),out[-1].transpose(0,1)

    def get_action_and_stats(self, inputs, masks=None, memories=None, sequence_length=1):
        dist,mem=self.distribution(inputs,memories,sequence_length)
        raw=dist.deterministic_sample() if self.deterministic_rollout else dist.sample()
        action=AgentAction(raw,None)
        return action,{'env_action':action.to_action_tuple(clip=True),
                       'log_probs':ActionLogProbs(dist.log_prob(raw),None,None),
                       'entropy':dist.entropy()},mem

    def get_stats(self, inputs, actions, masks=None, memories=None, sequence_length=1):
        dist,_=self.distribution(inputs,memories,sequence_length)
        return {'log_probs':ActionLogProbs(dist.log_prob(actions.continuous_tensor),None,None),
                'entropy':dist.entropy()}

    def forward(self, inputs, masks=None, memories=None):
        # Standard ModelSerializer supplies Unity layout, not Python rollout layout.
        return self.core(inputs[0],memories)


class BridgePolicy(TorchPolicy):
    def __init__(self, seed, behavior_spec, network_settings):
        super().__init__(seed,behavior_spec,network_settings,BridgeActor,{})
        self.m_size=self._export_m_size=1
        self.use_recurrent=True
        self.sequence_length=1


class BridgeTrainer(PPOTrainer):
    def create_policy(self, parsed_behavior_id, behavior_spec):
        if self.shared_critic or self.trainer_settings.behavioral_cloning is not None:
            raise ValueError('Bridge25 uses separate critic; built-in action BC is not validated')
        return BridgePolicy(self.seed,behavior_spec,self.trainer_settings.network_settings)


def register():
    from mlagents.plugins import all_trainer_types,all_trainer_settings
    all_trainer_types['bridge25ppo']=BridgeTrainer
    all_trainer_settings['bridge25ppo']=PPOSettings


if __name__=='__main__':
    raise SystemExit('Connection module only. No training started. Use verification scripts.')
