import unittest,math
import numpy as np
from mlagents.torch_utils import torch
from MazeBalancedDemonstrations import bottleneck_weights
from TrainMazeBottleneck import noise_calibration_loss

class BottleneckTrainingTests(unittest.TestCase):
    def test_only_critical_region_receives_local_boost(self):
        obs=np.zeros((3,14));obs[:,2:4]=np.array([[-8,-5],[20,20],[-8,5]])/30
        np.testing.assert_array_equal(bottleneck_weights(obs,np.ones(3,dtype=int)),[24,1,1])
        np.testing.assert_array_equal(bottleneck_weights(obs,np.ones(3,dtype=int),True),[24,12,12])
    def test_noise_gradient_reduces_excess_noise_without_changing_actions(self):
        log_sigma=torch.tensor([0.0],requires_grad=True)
        noise_calibration_loss(log_sigma).backward()
        self.assertGreater(log_sigma.grad.item(),0)
        self.assertLess(noise_calibration_loss(torch.tensor([math.log(.2)])).item(),1e-10)
