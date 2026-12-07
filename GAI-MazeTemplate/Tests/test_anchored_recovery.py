import unittest,torch
from MazeAnchoredRecovery import AnchoredResidualMean
class AnchoredRecoveryTests(unittest.TestCase):
    def test_exact_initial_identity_and_hidden_gradient(self):
        torch.manual_seed(83);base=torch.nn.Linear(256,2);head=AnchoredResidualMean(base);x=torch.randn(128,256)
        self.assertTrue(torch.equal(head(x),base(x)))
        gradient=torch.autograd.grad(head(x).square().mean(),head.recovery_head[0].weight)[0]
        self.assertGreater(float(gradient.norm()),0)
        self.assertTrue(all(not p.requires_grad for p in head.recovery_origin.parameters()))
    def test_reference_reset_returns_baseline(self):
        base=torch.nn.Linear(256,2);head=AnchoredResidualMean(base);x=torch.randn(20,256)
        with torch.no_grad():head.recovery_head[-1].bias.add_(.1)
        self.assertFalse(torch.equal(head(x),base(x)))
        head.reset_reference();self.assertTrue(torch.equal(head(x),base(x)))
if __name__=='__main__':unittest.main()
