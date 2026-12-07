import copy,unittest
import numpy as np
from MazeWallStageGate import assess
from MazeWallDemonstrations import sample
def baseline():return [dict(mode=m,spawn=s,slot=i*8+s-1,seed=i+1,outcome='Timeout',highest_stage=1 if s==6 else 0) for m in ['fixed','low','high','native'] for s in range(1,9) for i in range(8)]
class GateTests(unittest.TestCase):
    def test_growth_allows_extension(self):
        a=baseline();b=copy.deepcopy(a);b[0]['highest_stage']=1;self.assertTrue(assess(a,b)['extend'])
    def test_no_change_no_extension(self):self.assertFalse(assess(baseline(),baseline())['extend'])
    def test_s6_loss_blocks(self):
        a=baseline();b=copy.deepcopy(a);b[0]['highest_stage']=1;next(r for r in b if r['spawn']==6)['highest_stage']=0;self.assertFalse(assess(a,b)['extend'])
    def test_new_fall_blocks(self):
        a=baseline();b=copy.deepcopy(a);b[0]['highest_stage']=1;b[1]['outcome']='Fall';self.assertFalse(assess(a,b)['extend'])
    def test_only_native_gain_not_learning_evidence(self):
        a=baseline();b=copy.deepcopy(a);b[-1]['highest_stage']=1;self.assertFalse(assess(a,b)['extend'])
    def test_partial_growth_is_reported_not_hidden(self):
        a=baseline();a[8]['highest_stage']=2;b=copy.deepcopy(a);b[8]['highest_stage']=1;b[0]['highest_stage']=1
        g=assess(a,b);self.assertTrue(g['extend']);self.assertEqual(g['gains']['inner'],-1)
    def test_balanced_sampling_preserves_routes(self):
        d=np.load('Diagnostics/WallRecovery10k/training.npz');ix=sample(d['spawns'],d['kinds'],np.random.default_rng(1))
        self.assertEqual(len(set(ix)),256)
        for s in range(1,9):
            subset=ix[d['spawns'][ix]==s];self.assertEqual(len(subset),32)
            self.assertEqual(sum(d['kinds'][subset]==(2 if s==6 else 1)),24 if s==6 else 16)
