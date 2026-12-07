import unittest
import numpy as np
from MazeBalancedDemonstrations import critical_weights,balanced_demo_to_buffer

class CornerSamplingTests(unittest.TestCase):
    def test_turn_neighborhood_recovery_and_spawn6_weights(self):
        obs=np.zeros((20,14));obs[:,4]=0.5
        actions=np.zeros((20,2));actions[:,0]=0.5
        actions[8]=[0,0.5]
        obs[17,4]=0
        w=critical_weights(obs,actions)
        self.assertTrue(np.all(w[5:12]==8))
        self.assertEqual(w[17],6)
        self.assertEqual(w[0],1)
        np.testing.assert_array_equal(critical_weights(obs,actions,True),w*3)
    def test_recurrent_sampling_is_rejected(self):
        with self.assertRaises(ValueError):balanced_demo_to_buffer('unused',2)
