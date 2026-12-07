import unittest
import tempfile,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from types import SimpleNamespace
from MazeFiniteRecovery import relative_escape_objective,finite_proposal

class FiniteRecoveryTests(unittest.TestCase):
    def test_baseline_normalization_and_finite_zero_reference(self):
        labels=[(0,0,1,'action'),(0,0,1,'speed')]
        v=torch.tensor([.2,.0001],requires_grad=True)
        self.assertAlmostEqual(float(relative_escape_objective(v,labels,v.detach())),1.,places=6)
        loss=relative_escape_objective(v,labels,torch.zeros(2));loss.backward()
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_escape_weight_and_equal_episode_weight(self):
        labels=[(0,0,1,'action'),(0,0,2,'action'),(1,0,1,'action')]
        v=torch.tensor([3.,0.,4.])
        self.assertAlmostEqual(float(relative_escape_objective(v,labels,torch.ones(3))),3.,places=6)

    def test_speed_still_contributes(self):
        labels=[(0,0,1,'action'),(0,0,1,'speed')]
        v=torch.tensor([0.,1.],requires_grad=True)
        relative_escape_objective(v,labels,torch.ones(2)).backward()
        self.assertGreater(float(v.grad[1]),0.)

    def test_probe_exception_restores_policy(self):
        actor=torch.nn.Linear(1,1,bias=False);original=actor.weight.detach().clone()
        data=SimpleNamespace(matched=np.array([True]),evaluate_focused=lambda a:(torch.ones(2),0.,torch.ones(1),torch.ones(1)))
        def crash(params,*args):
            with torch.no_grad():params[0].add_(1)
            raise RuntimeError('probe failure')
        with patch('MazeFiniteRecovery.objective_gradients',return_value=torch.ones(2,1)),patch('MazeFiniteRecovery.objective_values',return_value=torch.ones(2)),patch('MazeFiniteRecovery.p.linear_program_recovery_direction',return_value=(torch.ones(1),{})),patch('MazeFiniteRecovery.adaptive_proposal',side_effect=crash):
            with self.assertRaises(RuntimeError):finite_proposal(data,actor,full=torch.ones(8,1),segments=torch.ones(1,1),legacy_focus=torch.ones(2,1))
        self.assertTrue(torch.equal(actor.weight,original))

    def test_scheduled_update_uses_new_proposal_and_stops_after_rejection(self):
        from MazeRecoveryUpdates import scheduled_update
        actor=torch.nn.Linear(1,1,bias=False);original=actor.weight.detach().flatten().clone()
        state={};bc=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[state]),policy=SimpleNamespace(actor=actor,get_current_step=lambda:1152),protected_data=object())
        result=dict(accepted=False,after=[1.,1.],direction_rounds=[dict(linear_program={})])
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'MAZE_PROTECTED_LOG':str(Path(folder)/'log.jsonl')}),patch('MazeShortEscapeGate.require_short_escape_gate'),patch('MazeFiniteRecovery.finite_proposal',return_value=(original,result)) as proposal:
            scheduled_update(bc);scheduled_update(bc)
            self.assertEqual(proposal.call_count,1)
            self.assertEqual(state['maze_tuned_attempts'],1)
            self.assertTrue(state['maze_tuned_blocked'])
        self.assertTrue(torch.equal(actor.weight.detach().flatten(),original))

if __name__=='__main__':unittest.main()
