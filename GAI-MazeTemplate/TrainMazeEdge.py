"""Spawn-8 recovery BC with a frozen previous-policy preservation objective.
The frozen policy is used only by the trainer, never by the Unity inference agent.
"""
from copy import deepcopy
import TrainMazeBottleneck
import TrainMazeImitation
from MazeBalancedDemonstrations import edge_demo_to_buffer
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.torch_utils import torch

def preservation_loss(predicted,reference,vector_observations):
    x=vector_observations[:,2]*30;z=vector_observations[:,3]*30
    preserve=~((x>23)&(z>-15)&(z<2))
    error=((predicted-reference)**2).mean(dim=1)
    return 0.5*(error*preserve).sum()/preserve.sum().clamp(min=1)

def anchored_update_batch(self,mini_batch_demo,n_sequences):
    if self.policy.use_recurrent or self.policy.behavior_spec.action_spec.discrete_size:
        raise ValueError('This preservation objective requires the project feed-forward continuous policy')
    if not hasattr(self,'maze_frozen_actor'):
        self.maze_frozen_actor=deepcopy(self.policy.actor)
        checkpoint=torch.load('results/MazeBottleneck_01/MazePurePolicy/checkpoint.pt',weights_only=False)
        self.maze_frozen_actor.load_state_dict(checkpoint['Policy'])
        self.maze_frozen_actor.requires_grad_(False)
        self.maze_frozen_actor.eval()
        self.maze_frozen_actor.action_model._deterministic=True
    tensors=[ModelUtils.list_to_tensor(o) for o in ObsUtil.from_buffer(mini_batch_demo,len(self.policy.behavior_spec.observation_specs))]
    expert=AgentAction.from_buffer(mini_batch_demo)
    selected,stats,_=self.policy.actor.get_action_and_stats(tensors,sequence_length=1)
    loss=self._behavioral_cloning_loss(selected,stats['log_probs'],expert)
    with torch.no_grad():
        previous=self.maze_frozen_actor.get_action_and_stats(tensors,sequence_length=1)[0].continuous_tensor.clamp(-3,3)/3
    loss=loss+preservation_loss(selected.continuous_tensor/3,previous,tensors[1])
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}

TrainMazeImitation._original_update_batch=anchored_update_batch
TrainMazeImitation.bc_module.demo_to_buffer=edge_demo_to_buffer
if __name__=='__main__':
    TrainMazeImitation.main()
