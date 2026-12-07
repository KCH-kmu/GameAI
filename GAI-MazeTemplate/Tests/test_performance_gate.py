import unittest,copy
from MazePerformanceGate import assess
from MazeStageTraining import bounded_proposal
import torch

def trials():
    return [dict(spawn=s,mode=m,slot=i*8+s-1,seed=101+i*800000+(s-1)*100000,outcome='Goal',seconds=30.)
            for m in ['fixed','low','high'] for s in range(1,9) for i in range(8)]

class PerformanceGateTests(unittest.TestCase):
    def test_unchanged_is_preserved_not_improved(self):
        r=assess(trials(),trials());self.assertTrue(r['preservation_passed']);self.assertFalse(r['accept_candidate'])
    def test_faster_with_same_successes_can_pass(self):
        a=trials();b=copy.deepcopy(a)
        for r in b:r['seconds']-=1
        self.assertTrue(assess(a,b)['accept_candidate'])
    def test_one_lost_success_or_fall_cannot_be_hidden(self):
        a=trials();b=copy.deepcopy(a)
        for r in b:r['seconds']-=2
        b[0]['outcome']='Fall';self.assertFalse(assess(a,b)['preservation_passed'])
    def test_start_regression_cannot_be_hidden_by_other_starts(self):
        a=trials();b=copy.deepcopy(a)
        for r in b:r['seconds']+=2 if r['spawn']==4 else -2
        self.assertFalse(assess(a,b)['preservation_passed'])
    def test_missing_duplicate_unpaired_rejected(self):
        a=trials();self.assertFalse(assess(a,a[:-1])['preservation_passed'])
        self.assertFalse(assess(a,a+[a[0]])['preservation_passed'])
        b=copy.deepcopy(a);b[0]['seed']+=1;self.assertFalse(assess(a,b)['preservation_passed'])
    def test_demo_error_worsening_is_not_a_veto(self):
        old=(torch.tensor([1.]),0.,torch.tensor([1.]),torch.tensor([1.]))
        new=(torch.tensor([2.]),.01,torch.tensor([2.]),torch.tensor([1.]))
        self.assertTrue(bounded_proposal(old,new))
        self.assertFalse(bounded_proposal(old,(new[0],.03,new[2],new[3])))

if __name__=='__main__':unittest.main()
