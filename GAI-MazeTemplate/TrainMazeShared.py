"""Source-aware retention across opposite approaches to the shared junction.
Source/spawn labels exist only in the BC batch, never the deployed policy input.
"""
from copy import deepcopy
import TrainMazeImitation
from MazeSharedDemonstrations import shared_demo_to_buffer,PRESERVE_KEY
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.torch_utils import torch
REFERENCE_CHECKPOINT='results/MazeBottleneck_01/MazePurePolicy/checkpoint.pt'

def source_preservation_loss(predicted,reference,preserve):
    return (((predicted-reference)**2).mean(1)*preserve).sum()/preserve.sum().clamp(min=1)

def source_update_batch(self,batch,n_sequences):
    if self.policy.use_recurrent or self.policy.behavior_spec.action_spec.discrete_size:
        raise ValueError('This trainer expects the project feed-forward continuous policy')
    if not hasattr(self,'maze_frozen_actor'):
        self.maze_frozen_actor=deepcopy(self.policy.actor)
        baseline=torch.load(REFERENCE_CHECKPOINT,weights_only=False)
        self.maze_frozen_actor.load_state_dict(baseline['Policy'])
        self.maze_frozen_actor.requires_grad_(False);self.maze_frozen_actor.eval()
        self.maze_frozen_actor.action_model._deterministic=True
    obs=[ModelUtils.list_to_tensor(o) for o in ObsUtil.from_buffer(batch,len(self.policy.behavior_spec.observation_specs))]
    actions,stats,_=self.policy.actor.get_action_and_stats(obs,sequence_length=1)
    expert=AgentAction.from_buffer(batch)
    loss=TrainMazeImitation.environment_action_bc_loss(self,actions,stats['log_probs'],expert)
    with torch.no_grad():
        reference=self.maze_frozen_actor.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor.clamp(-3,3)/3
    preserve=ModelUtils.list_to_tensor(batch[PRESERVE_KEY]).reshape(-1)
    loss=loss+source_preservation_loss(actions.continuous_tensor/3,reference,preserve)
    sigma=self.policy.actor.action_model._continuous_distribution.log_sigma
    old_sigma=self.maze_frozen_actor.action_model._continuous_distribution.log_sigma
    # Keep exploration comparable to the accepted baseline instead of shrinking it again.
    loss=loss+0.05*torch.mean((sigma-old_sigma)**2)
    self.optimizer.zero_grad();loss.backward();self.optimizer.step()
    return {'loss':loss.item()}

TrainMazeImitation._original_update_batch=source_update_batch
TrainMazeImitation.bc_module.demo_to_buffer=shared_demo_to_buffer
if __name__=='__main__':TrainMazeImitation.main()
