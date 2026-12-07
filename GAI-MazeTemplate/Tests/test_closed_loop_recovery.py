import unittest,numpy as np,torch
from MazeRecoveryObjectives import recovery_terms,recovery_objective
from MazeClosedLoopProtection import trajectory_metrics,local_recovery_gate
class ClosedLoopTests(unittest.TestCase):
    def test_gap_cannot_be_mistaken_for_temporal_sequence(self):
        p=torch.zeros(5,2);v,l=recovery_terms(p,p,np.zeros(5,int),np.zeros(5,int),np.array([0,1,3,4,5]),np.ones(5,int))
        self.assertFalse(any(x[-1]=='persistent_action_bias' for x in l))
    def test_backward_direction_penalized_even_at_correct_speed(self):
        p=torch.tensor([[-1.,0.]]*5,requires_grad=True);t=-p.detach()
        v,l=recovery_terms(p,t,np.zeros(5,int),np.zeros(5,int),np.arange(5),np.ones(5,int))
        self.assertEqual(float(v[l.index((0,0,1,'speed'))]),0)
        self.assertGreater(float(v[l.index((0,0,1,'direction'))]),0)
        recovery_objective(v,l).backward();self.assertGreater(float(p.grad.norm()),0)
    def test_episode_boundary_not_joined(self):
        p=torch.zeros(6,2);v,l=recovery_terms(p,p,np.zeros(6,int),np.array([0]*3+[1]*3),np.arange(6),np.ones(6,int))
        self.assertFalse(any(x[-1]=='persistent_action_bias' for x in l))
    def test_full_stall_is_seen_outside_known_corners(self):
        tail=[dict(t=i*.2,x=100,z=100,vx=0,vz=0,ax=.4,az=0) for i in range(51)]
        self.assertAlmostEqual(trajectory_metrics(tail)['longest_stall'],10)
    def test_moving_loop_is_seen_without_stall(self):
        tail=[dict(t=i*.2,x=np.cos(i*.2*2*np.pi/5),z=np.sin(i*.2*2*np.pi/5),vx=1,vz=0,ax=.4,az=0) for i in range(51)]
        m=trajectory_metrics(tail);self.assertEqual(m['longest_stall'],0);self.assertGreater(m['loop_windows'],0)
    def test_missing_local_evidence_blocks_training(self):self.assertFalse(local_recovery_gate([])['passed'])
if __name__=='__main__':unittest.main()
