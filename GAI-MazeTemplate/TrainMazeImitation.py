"""Project-local BC fixes: record alignment and deterministic mean supervision.
Recorder actions use environment units; policy means use 3x environment units.
BC uses mean/3 (unclamped gradients); Unity inference still clips as usual.
Does not change PPO loss, runtime actions, raw demos, or installed packages.
"""
from mlagents.torch_utils import torch
from mlagents.trainers.torch_entities.components.bc.module import BCModule
import mlagents.trainers.torch_entities.components.bc.module as bc_module
from MazeAlignedDemonstrations import aligned_demo_to_buffer
from mlagents.trainers.learn import main
_original_bc_loss = BCModule._behavioral_cloning_loss
_original_update_batch = BCModule._update_batch

def deterministic_bc_update(self, *args, **kwargs):
    # Fit the policy mean to the teacher, not a fresh Gaussian sample.
    # Restore stochastic PPO action sampling even if a batch fails.
    action_model = self.policy.actor.action_model
    previous = action_model._deterministic
    action_model._deterministic = True
    try:
        return _original_update_batch(self, *args, **kwargs)
    finally:
        action_model._deterministic = previous

def environment_action_bc_loss(self, selected_actions, log_probs, expert_actions):
    if self.policy.behavior_spec.action_spec.discrete_size:
        return _original_bc_loss(self, selected_actions, log_probs, expert_actions)
    predicted = selected_actions.continuous_tensor
    if self.policy.actor.action_model.clip_action:
        # The supervised target is already in [-1,1]. Avoid zero gradients
        # beyond the export clamp while retaining the same action units.
        predicted = predicted / 3
    return torch.nn.functional.mse_loss(predicted, expert_actions.continuous_tensor)

BCModule._behavioral_cloning_loss = environment_action_bc_loss
BCModule._update_batch = deterministic_bc_update
bc_module.demo_to_buffer = aligned_demo_to_buffer
if __name__ == "__main__":
    main()
