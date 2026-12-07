import unittest
import torch
from types import SimpleNamespace
from MazeRecoveryUpdates import adaptive_proposal,settings,scheduled_update

class RecoveryUpdateTests(unittest.TestCase):
 def setup_probe(self):
  x=torch.nn.Parameter(torch.tensor([1.]))
  def evaluate():
   loss=x.detach().square().repeat(2)
   return loss,float((x.detach()-1).abs()),loss,torch.ones(2)
  return x,evaluate
 def test_larger_meaningful_step_and_exact_restore(self):
  x,e=self.setup_probe();candidate,r=adaptive_proposal([x],torch.tensor([.003]),e,lambda:x[:,None])
  self.assertTrue(r['accepted']);self.assertGreater(r['step'],.01);self.assertGreaterEqual(r['recovery_rms_change'],settings()['minimum_recovery_rms_change']);self.assertEqual(x.item(),1.);self.assertLess(candidate.item(),1.)
 def test_large_search_cannot_bypass_original_segment_guard(self):
  x,e=self.setup_probe()
  def conflict():
   v=e();return v[0],v[1],torch.tensor([2.])-x.detach(),torch.ones(1)
  _,r=adaptive_proposal([x],torch.tensor([.003]),conflict,lambda:x[:,None]);self.assertFalse(r['accepted']);self.assertEqual(x.item(),1.)
 def test_insignificant_change_is_not_counted_as_learning(self):
  x,e=self.setup_probe();_,r=adaptive_proposal([x],torch.tensor([1e-6]),e,lambda:x[:,None]);self.assertFalse(r['accepted']);self.assertEqual(x.item(),1.)
 def test_exception_restores_original_parameters(self):
  x,e=self.setup_probe();calls=0
  def fail():
   nonlocal calls
   calls+=1
   if calls>1:raise RuntimeError('probe error')
   return e()
  with self.assertRaises(RuntimeError):adaptive_proposal([x],torch.tensor([.1]),fail,lambda:x[:,None])
  self.assertEqual(x.item(),1.)
 def test_counter_cap_survives_repeated_trainer_calls(self):
  state={'maze_tuned_attempts':20};actor=torch.nn.Linear(1,1)
  bc=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[state]),policy=SimpleNamespace(actor=actor),protected_data=SimpleNamespace(matched=[True]))
  for _ in range(3):self.assertEqual(scheduled_update(bc)['Recovery/Actor Attempts'],20)
 def test_rejection_latch_does_not_retry_at_next_flush(self):
  state={'maze_tuned_attempts':3,'maze_tuned_blocked':True};actor=torch.nn.Linear(1,1)
  bc=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[state]),policy=SimpleNamespace(actor=actor),protected_data=SimpleNamespace(matched=[True]))
  self.assertEqual(scheduled_update(bc)['Recovery/Actor Attempts'],3)
if __name__=='__main__':unittest.main()
