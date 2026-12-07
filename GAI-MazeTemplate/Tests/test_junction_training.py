import unittest
import numpy as np
from MazeJunctionDemonstrations import junction_demo_to_buffer,junction_quotas,KIND_KEY
from MazeSharedDemonstrations import PRESERVE_KEY,SPAWN_KEY
from mlagents.trainers.trajectory import ObsUtil
class JunctionTrainingTests(unittest.TestCase):
    def test_equal_spawn_quotas_reserve_repairs_floor_and_retention(self):
        for s in range(1,9):self.assertEqual(sum(n for _,n in junction_quotas(s)),12288)
        self.assertEqual(dict(junction_quotas(8))['floor'],2048)
        self.assertEqual(dict(junction_quotas(3))['retain'],6144)
    def test_actual_buffer_keeps_repairs_and_floor_without_policy_input_labels(self):
        spec,b=junction_demo_to_buffer('Demonstrations/JunctionSuccess',1)
        b.shuffle(1)
        s=np.asarray(b[SPAWN_KEY]);k=np.asarray(b[KIND_KEY]);p=np.asarray(b[PRESERVE_KEY])
        self.assertEqual(b.num_experiences,98304)
        self.assertEqual([x.shape for x in spec.observation_specs],[(250,),(14,)])
        for spawn in [2,4,6]:self.assertEqual(int(((s==spawn)&(k==2)).sum()),4096)
        self.assertEqual(int(((s==8)&(k==2)).sum()),8192)
        self.assertEqual(int(((s==8)&(k==3)).sum()),2048)
        self.assertEqual(int(p[s==3].sum()),6144)
        o=np.asarray(b[ObsUtil.get_name_at(1)])
        self.assertGreater(int((o[:,6:14]<.5).any(1).sum()),100)
        self.assertEqual(len(b.make_mini_batch(0,512)[PRESERVE_KEY]),512)
