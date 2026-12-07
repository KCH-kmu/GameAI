import unittest
from types import SimpleNamespace as NS
from mlagents.torch_utils import torch
from TrainMazeImitation import environment_action_bc_loss

class ActionScalingTests(unittest.TestCase):
    def policy(self, clip=True):
        return NS(policy=NS(behavior_spec=NS(action_spec=NS(discrete_size=0)),actor=NS(action_model=NS(clip_action=clip))))
    def loss(self, raw, target, clip=True):
        return environment_action_bc_loss(self.policy(clip),NS(continuous_tensor=raw),None,NS(continuous_tensor=target))
    def test_exported_action_matches_demonstration(self):
        self.assertLess(self.loss(torch.tensor([1.8,-1.8]),torch.tensor([.6,-.6])).item(),1e-12)
    def test_small_raw_output_is_pushed_toward_correct_scale(self):
        raw=torch.tensor([.6],requires_grad=True)
        self.loss(raw,torch.tensor([.6])).backward()
        self.assertLess(raw.grad.item(),0)
    def test_saturated_mean_still_receives_corrective_gradient(self):
        raw=torch.tensor([4.],requires_grad=True)
        self.loss(raw,torch.tensor([1.])).backward()
        self.assertGreater(raw.grad.item(),0)
    def test_bc_uses_mean_and_restores_stochastic_policy(self):
        import TrainMazeImitation as module
        from unittest.mock import patch
        obj=self.policy();obj.policy.actor.action_model._deterministic=False
        def batch(*args):
            self.assertTrue(obj.policy.actor.action_model._deterministic)
            raise RuntimeError('batch failure')
        with patch.object(module,'_original_update_batch',batch):
            with self.assertRaises(RuntimeError):module.deterministic_bc_update(obj)
        self.assertFalse(obj.policy.actor.action_model._deterministic)
    def test_unclipped_policy_is_not_rescaled(self):
        self.assertEqual(self.loss(torch.tensor([.6]),torch.tensor([.6]),False).item(),0)

if __name__ == '__main__':unittest.main()
