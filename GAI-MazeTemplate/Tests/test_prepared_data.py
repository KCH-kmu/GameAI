import unittest,numpy as np,torch
from MazePreparedDemonstrations import select_unique
from TrainMazeDirectionRepair import prepared_objective
class PreparedDataTests(unittest.TestCase):
 def test_balanced_unique_no_replacement_even_with_extreme_weights(self):
    sp=np.repeat(np.arange(1,9),600);retain=np.tile(np.arange(600)<100,8);verified=np.zeros(4800,dtype=bool);verified[1800:1805]=True
    weights=np.ones(4800);weights[1800:1805]=1e9
    ids=select_unique(sp,retain,verified,weights,512)
    self.assertEqual(len(ids),4096);self.assertEqual(len(np.unique(ids)),4096)
    self.assertTrue(all((sp[ids]==s).sum()==512 for s in range(1,9)))
    self.assertEqual(np.isin(ids,np.arange(1800,1805)).sum(),5)
 def test_small_pool_fails_instead_of_padding_duplicates(self):
    sp=np.repeat(np.arange(1,9),8)
    with self.assertRaises(ValueError):select_unique(sp,np.zeros(64,bool),np.zeros(64,bool),np.ones(64))
 def test_expert_targets_are_not_clipped_or_filtered_by_location_speed_floor(self):
    pred=torch.tensor([[1.,0.],[0.,1.]],requires_grad=True);base=pred.detach().clone();expert=torch.tensor([[-1.,0.],[1.,0.]])
    loss=prepared_objective(pred,base,expert,torch.tensor([1.,0.]));self.assertAlmostEqual(loss.item(),2.)
    g=torch.autograd.grad(loss,pred)[0];self.assertGreater(g[0,0].item(),0);self.assertEqual(g[1].abs().sum().item(),0)
 def test_all_recovery_or_all_retention_batches_are_finite(self):
    for flag in [0.,1.]:self.assertTrue(torch.isfinite(prepared_objective(torch.ones(3,2),torch.zeros(3,2),torch.ones(3,2),torch.full((3,),flag))))
