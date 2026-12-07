import unittest
from pathlib import Path
import numpy as np
from mlagents.trainers.demo_loader import load_demonstration
from mlagents.trainers.buffer import BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeAlignedDemonstrations import aligned_demo_to_buffer

class AlignmentTests(unittest.TestCase):
    def test_observations_pair_with_next_record_action_and_stop_at_terminal(self):
        file=str(next(Path('Demonstrations/RecoverySuccess').glob('*.demo')))
        spec,pairs,_=load_demonstration(file)
        end=next(i for i,p in enumerate(pairs) if p.agent_info.done)
        _,buf=aligned_demo_to_buffer(file,1,spec)
        self.assertEqual(buf.num_experiences,end)
        for i in range(end):
            np.testing.assert_allclose(buf[BufferKey.CONTINUOUS_ACTION][i],pairs[i+1].action_info.continuous_actions)
            np.testing.assert_allclose(buf[ObsUtil.get_name_at(1)][i],pairs[i].agent_info.observations[1].float_data.data)
        self.assertTrue(buf[BufferKey.DONE][-1])
    def test_file_boundaries_do_not_add_transitions(self):
        files=list(Path('Demonstrations/RecoverySuccess').glob('*.demo'))
        expected=sum(aligned_demo_to_buffer(str(f),1)[1].num_experiences for f in files)
        self.assertEqual(aligned_demo_to_buffer('Demonstrations/RecoverySuccess',1)[1].num_experiences,expected)
