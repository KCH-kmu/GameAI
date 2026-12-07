"""Train recovery from policy-visited corner states and calibrate action noise.
No inference-time steering, planner, action override, or new observation input.
"""
import math
import TrainMazeCorners
import TrainMazeImitation
from MazeBalancedDemonstrations import bottleneck_demo_to_buffer
from mlagents.torch_utils import torch

def noise_calibration_loss(log_sigma):
    # Raw standard deviation 0.2 corresponds to environment-action std 0.067.
    # This is a soft training objective, not a runtime clamp or forced value.
    return 0.05*torch.mean((log_sigma-math.log(0.2))**2)

def calibrated_bc_loss(self,selected_actions,log_probs,expert_actions):
    mean_loss=TrainMazeImitation.environment_action_bc_loss(self,selected_actions,log_probs,expert_actions)
    distribution=self.policy.actor.action_model._continuous_distribution
    if distribution.conditional_sigma:
        raise ValueError('This calibration is configured for the project global Gaussian std')
    return mean_loss+noise_calibration_loss(distribution.log_sigma)

TrainMazeImitation.bc_module.demo_to_buffer=bottleneck_demo_to_buffer
TrainMazeImitation.BCModule._behavioral_cloning_loss=calibrated_bc_loss
if __name__=='__main__':
    TrainMazeImitation.main()
