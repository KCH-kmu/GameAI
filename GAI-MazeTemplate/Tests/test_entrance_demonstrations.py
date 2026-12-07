import unittest
import numpy as np
from MazeEntranceDemonstrations import balanced_indices

class EntranceTests(unittest.TestCase):
    def test_each_start_equal_no_duplicate_rows_and_corner_entry_coverage(self):
        starts=np.repeat(np.arange(1,9),100);phases=np.tile(np.r_[np.zeros(60),np.ones(20),np.full(20,2)],8)
        ix=balanced_indices(starts,phases,np.random.default_rng(97))
        self.assertEqual(len(ix),256);self.assertEqual(len(set(ix)),256)
        for s in range(1,9):
            chosen=ix[starts[ix]==s];self.assertEqual(len(chosen),32)
            self.assertGreaterEqual((phases[chosen]==1).sum(),8);self.assertGreaterEqual((phases[chosen]==2).sum(),8)
    def test_missing_start_fails(self):
        with self.assertRaises(ValueError):balanced_indices(np.ones(100),np.zeros(100),np.random.default_rng(97))
    def test_sparse_corner_pool_still_balanced_without_duplication(self):
        starts=np.repeat(np.arange(1,9),40);phases=np.zeros(320)
        ix=balanced_indices(starts,phases,np.random.default_rng(97))
        self.assertEqual(len(set(ix)),256)

if __name__=='__main__':unittest.main()
