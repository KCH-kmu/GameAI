import json,tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import torch
from MazeShortEscapeGate import assess,require_short_escape_gate,confirmed_escape

class ShortEscapeGateTests(unittest.TestCase):
 def test_goal_before_hold_completion_is_valid_recovery(self):
  self.assertTrue(confirmed_escape('Goal',1.,120.,5))
 def test_late_goal_does_not_pass_short_horizon(self):
  self.assertFalse(confirmed_escape('Goal',11.,120.,10))
  self.assertFalse(confirmed_escape('Timeout',120.,120.,10))
 def cases(self):
  cases=[]
  for s,k in [(2,'loop'),(4,'wall_stall'),(5,'loop'),(6,'wall_stall')]:
   for mode in ['fixed','low','high']:
    metrics=dict(goal=True,falls=0,timeouts=0,reentries=0,normalized_time=2.,escape_5s=True,escape_10s=True,wall_stall_seconds_5=0.,wall_stall_seconds_10=0.,loop_seconds_5=0.,loop_seconds_10=0.)
    cases.append(dict(id=f'{s}-{mode}',spawn=s,kind=k,partition='development',mode=mode,teacher=False,verified=True,before=metrics.copy(),after=metrics.copy()))
  return cases
 def test_complete_safe_physical_evidence(self):self.assertTrue(assess(self.cases())['passed'])
 def test_missing_loop_cannot_hide_behind_other_cases(self):
  c=self.cases();c=[x for x in c if x['spawn']!=2];self.assertFalse(assess(c)['passed'])
 def test_offline_passed_flag_without_rollouts_is_rejected(self):
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/'gate.json';p.write_text(json.dumps(dict(passed=True,cases=[],bindings={})))
   with self.assertRaises(RuntimeError):require_short_escape_gate(p)
 def test_no_actual_escape_is_rejected_even_if_goal_later(self):
  c=self.cases();c[0]['after']['escape_10s']=False;self.assertFalse(assess(c)['passed'])
 def test_lost_success_is_not_offset_by_another_case(self):
  c=self.cases();c[0]['after']['goal']=False;self.assertFalse(assess(c)['passed'])
 def test_final_partition_cannot_be_approval_data(self):
  c=self.cases();c[0]['partition']='sealed_final';self.assertFalse(assess(c)['passed'])
 def test_no_model_update_if_entry_point_is_bypassed(self):
  from MazeRecoveryUpdates import scheduled_update
  actor=torch.nn.Linear(1,1);snapshot={k:v.clone() for k,v in actor.state_dict().items()}
  bc=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{}]),policy=SimpleNamespace(actor=actor),protected_data=object())
  with patch('MazeShortEscapeGate.require_short_escape_gate',side_effect=RuntimeError('blocked')),patch('MazeFiniteRecovery.finite_proposal') as propose:
   with self.assertRaises(RuntimeError):scheduled_update(bc)
   propose.assert_not_called()
  self.assertTrue(all(torch.equal(v,actor.state_dict()[k]) for k,v in snapshot.items()))

if __name__=='__main__':unittest.main()
