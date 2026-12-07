import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
import MazePreparedDemonstrations as p
from MazeSharedDemonstrations import PRESERVE_KEY
from MazeMatchedTraining import append_matched,MATCHED_KEY,add_matched_head

class MatchedTrainingTests(unittest.TestCase):
 def test_head_seed_is_independent_of_trainer_rng_consumption(self):
  from types import SimpleNamespace
  def actor():return SimpleNamespace(action_model=SimpleNamespace(_continuous_distribution=SimpleNamespace(mu=torch.nn.Linear(3,2))),named_parameters=lambda:[])
  a,b=actor(),actor();torch.manual_seed(1);state=torch.get_rng_state();add_matched_head(a);self.assertTrue(torch.equal(state,torch.get_rng_state()))
  torch.rand(100);add_matched_head(b)
  for k,v in a.action_model._continuous_distribution.mu.recovery_head.state_dict().items():self.assertTrue(torch.equal(v,b.action_model._continuous_distribution.mu.recovery_head.state_dict()[k]))
 def base(self):
  b=AgentBuffer()
  for k,v in {BufferKey.DONE:[False],BufferKey.ENVIRONMENT_REWARDS:[.7],ObsUtil.get_name_at(0):np.ones((1,250)),ObsUtil.get_name_at(1):np.ones((1,14)),BufferKey.CONTINUOUS_ACTION:[[.1,.2]],BufferKey.PREV_ACTION:np.empty((1,0)),p.SPAWN_KEY:[1],PRESERVE_KEY:[1],p.KIND_KEY:[0],p.SOURCE_KEY:[9],p.FILE_KEY:[4],p.EPISODE_KEY:[0],p.ROW_KEY:[0],p.REPAIR_KEY:[0],p.VERIFIED_KEY:[0],p.FOCUS_KEY:[0],p.PHASE_KEY:[0]}.items():b[k].extend(v)
  return b
 def test_preserves_original_rows_and_appends_native_actions_once(self):
  with tempfile.TemporaryDirectory() as d:
   src=Path(d)/'s.json';src.write_text('{}');b=self.base();snapshot={k:np.array(v).copy() for k,v in b.items()}
   seq=dict(case_id='teacher',spawn=4,source=src,observations=[np.zeros((3,250)),np.zeros((3,14))],actions=np.array([[.2,.3],[.4,.5],[.6,.7]]),seconds=np.array([0.,.1,2.1]))
   append_matched(b,[seq])
   for k,v in snapshot.items():np.testing.assert_array_equal(np.array(b[k])[:1],v)
   np.testing.assert_array_equal(np.array(b[BufferKey.CONTINUOUS_ACTION])[1:],seq['actions'])
   self.assertEqual(list(b[p.SOURCE_KEY]),[9,10,11,12]);self.assertEqual(list(b[MATCHED_KEY]),[0,1,1,1]);self.assertEqual(list(b[p.PHASE_KEY]),[0,1,1,2]);self.assertTrue(b[BufferKey.DONE][-1])
 def test_unknown_field_fails_closed(self):
  b=self.base();b['unknown'].extend([0])
  with self.assertRaises(ValueError):append_matched(b,[])
if __name__=='__main__':unittest.main()
