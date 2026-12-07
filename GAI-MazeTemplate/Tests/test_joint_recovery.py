import unittest
from types import SimpleNamespace
import torch
from MazeProtectedRecovery import (JointResidualMean,project_common_descent,
    protected_proposal,flat_parameters,critic_only_update)

class JointRecoveryTests(unittest.TestCase):
    def test_original_segment_bound_prevents_cumulative_drift(self):
        p=torch.nn.Parameter(torch.tensor([1.]))
        def evaluate():return p.detach().square(),0.,p.detach().square(),torch.tensor([.8])
        _,r=protected_proposal([p],torch.ones(1),evaluate)
        self.assertFalse(r['accepted']);self.assertEqual(p.item(),1.)
    def test_local_regression_rejected_even_if_mean_improves(self):
        p=torch.nn.Parameter(torch.tensor([1.]))
        def evaluate():return p.detach().square(),0.,torch.stack([2-p.detach()[0]])
        candidate,r=protected_proposal([p],torch.ones(1),evaluate)
        self.assertFalse(r['accepted']);self.assertEqual(p.item(),1.)
    def test_zero_head_and_two_axis_capacity(self):
        torch.manual_seed(1);base=torch.nn.Linear(3,2);head=JointResidualMean(base)
        x=torch.randn(12,3)
        self.assertTrue(torch.equal(base(x),head(x)))
        with torch.no_grad():head.recovery_head[-1].bias.copy_(torch.tensor([1.,-2.]))
        self.assertTrue(torch.allclose(head(x)-base(x),torch.tensor([3.,-6.]).expand(12,2),atol=1e-6))
    def test_conflict_projection_and_opposition(self):
        g=torch.tensor([[1.,0.],[-1.,1.],[0.,2.]])
        d=project_common_descent(g);self.assertTrue(bool((g@d>=-1e-9).all()));self.assertGreater(d.norm(),0)
        d=project_common_descent(torch.tensor([[1.,0.],[-1.,0.]]));self.assertEqual(float(d.norm()),0.)
    def test_rejected_probe_restores_exactly(self):
        p=torch.nn.Parameter(torch.tensor([0.]));before=p.detach().clone()
        candidate,r=protected_proposal([p],torch.ones(1),lambda:(torch.tensor([float(p.detach().square()+1)]),float(p.detach().abs())))
        self.assertFalse(r['accepted']);self.assertTrue(torch.equal(p,before));self.assertTrue(torch.equal(candidate,before))
    def test_accepted_probe_also_restores(self):
        p=torch.nn.Parameter(torch.tensor([1.]));candidate,r=protected_proposal([p],torch.ones(1),lambda:(p.detach().square(),0.))
        self.assertTrue(r['accepted']);self.assertEqual(p.item(),1.);self.assertLess(candidate.item(),1.)
    def test_ppo_actor_frozen_and_restored_even_on_error(self):
        actor=torch.nn.Linear(2,2);actor.bias.requires_grad_(False)
        opt=SimpleNamespace(policy=SimpleNamespace(actor=actor),hyperparameters=SimpleNamespace(shared_critic=False))
        def fake(opt):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in opt.policy.actor.parameters()))
            raise RuntimeError('test')
        with self.assertRaises(RuntimeError):critic_only_update(fake,opt)
        self.assertTrue(actor.weight.requires_grad);self.assertFalse(actor.bias.requires_grad)

if __name__=='__main__':unittest.main()
