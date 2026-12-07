import unittest
from MazeRolloutProtection import cohort_gate,rollout_gate,region_seconds
def row(t=20,outcome='Goal'):return dict(seconds=t,outcome=outcome)
class RolloutProtectionTests(unittest.TestCase):
    def test_region_dwell_survives_grid_boundary_jitter(self):
        tail=[dict(t=i*.2,x=-12+(-1)**i*.0001,z=-5) for i in range(20)]
        self.assertAlmostEqual(region_seconds(tail,[-12,-5]),3.8)
    def test_coarse_trajectory_rejected(self):
        with self.assertRaises(ValueError):region_seconds([dict(t=0,x=0,z=0),dict(t=4,x=0,z=0)],[0,0])
    def test_loss_of_success_cannot_hide_behind_faster_successes(self):
        r=cohort_gate([row() for _ in range(32)],[row(1) for _ in range(31)]+[row(120,'Timeout')],10)
        self.assertFalse(r['passed']);self.assertIn('successes_decreased',r['reasons'])
    def test_tail_regression_even_when_mean_improves(self):
        r=cohort_gate([row() for _ in range(32)],[row(1) for _ in range(28)]+[row(40) for _ in range(4)],10)
        self.assertFalse(r['passed']);self.assertIn('tail_normalized_time_increased',r['reasons'])
    def test_equal_results_pass(self):self.assertTrue(cohort_gate([row()]*8,[row()]*8,10)['passed'])
    def test_missing_cohort_fails_closed(self):self.assertFalse(rollout_gate([],[])['passed'])
    def test_nan_fails(self):
        with self.assertRaises(ValueError):cohort_gate([row()],[row(float('nan'))],10)
if __name__=='__main__':unittest.main()
