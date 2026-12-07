import unittest,numpy as np,torch,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Diagnostics/FocusedRecovery/deps'))
from MazeProtectedRecovery import balanced_recovery_loss,constrained_recovery_direction,linear_program_recovery_direction
class FocusedRecoveryTests(unittest.TestCase):
    def test_lp_finds_shared_positive_direction(self):
        goals=torch.eye(2);constraints=torch.tensor([[1.,-.1],[-.1,1.]])
        d,info=linear_program_recovery_direction(goals,constraints,goals)
        self.assertTrue(info['success']);self.assertGreater(info['normalized_focus_margin'],0)
        self.assertTrue(bool((goals@d>0).all()));self.assertTrue(bool((constraints@d>=-1e-9).all()))
    def test_lp_identifies_zero_progress_under_opposing_constraints(self):
        goals=torch.eye(2);constraints=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        d,info=linear_program_recovery_direction(goals,constraints,goals)
        self.assertTrue(info['success']);self.assertAlmostEqual(info['normalized_focus_margin'],0)
        self.assertAlmostEqual(float(d.norm()),0)
    def test_equal_phase_gradient_keeps_escape_influence(self):
        errors=torch.tensor([4.]+[0.]*99,requires_grad=True)
        loss=balanced_recovery_loss(errors,np.zeros(100),np.array([1]+[2]*99))
        gradient=torch.autograd.grad(loss,errors)[0]
        self.assertAlmostEqual(float(gradient[0]),.5)
        self.assertAlmostEqual(float(gradient[1:].sum()),.5,places=6)
    def test_long_onward_phase_cannot_dilute_escape(self):
        errors=torch.tensor([4.]+[0.]*99)
        self.assertEqual(float(balanced_recovery_loss(errors,np.zeros(100),np.array([1]+[2]*99))),2.)
    def test_equal_episode_weight_not_episode_length(self):
        e=torch.tensor([4.,4.]+[0.]*20);f=np.array([0,0]+[1]*20);p=np.array([1,2]+[1,2]*10)
        self.assertEqual(float(balanced_recovery_loss(e,f,p)),2.)
    def test_constraints_cannot_be_dominated_by_other_starts(self):
        g=torch.tensor([[1.,0.],[1.,1.]])
        constraints=torch.tensor([[-1.,0.]])
        d=constrained_recovery_direction(g,constraints,torch.tensor([[0.,1.]]))
        self.assertGreaterEqual(float(constraints@d),-1e-9)
    def test_missing_recovery_is_not_silent_zero(self):
        with self.assertRaises(ValueError):balanced_recovery_loss(torch.tensor([]),np.array([]),np.array([]))
if __name__=='__main__':unittest.main()
