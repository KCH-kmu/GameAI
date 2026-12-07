"""Match deterministic Unity action commands, before collision/physics response.

Input is the raw environment action mean (policy internal mean already /3).
MazeMatchedRecovery clamps axes, FP_0000000_Agent clamps Vector2 magnitude,
then multiplies XZ by moveSpeed. We compare velocity/moveSpeed to preserve
the previous loss units and isolate the action-transform change.
"""
import torch

def applied_movement(raw_action):
    axes=raw_action.clamp(-1.,1.)
    return axes/torch.linalg.vector_norm(axes,dim=-1,keepdim=True).clamp_min(1.)

def movement_imitation_loss(raw_prediction,recorded_action):
    return (applied_movement(raw_prediction)-applied_movement(recorded_action)).square().mean()
