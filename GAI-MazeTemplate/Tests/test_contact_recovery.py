import unittest
import numpy as np
import torch
from MazeContactRecovery import contact_targets,separation_loss

class ContactRecoveryTests(unittest.TestCase):
 def row(self):return dict(t=1.,contactAge=0.,velocity=[0,0,0],action=[0,.6],contacts=[dict(normal=[0,1,0]),dict(normal=[0,0,1])])
 def test_only_horizontal_verified_outward_teacher_targets(self):
  rows=[self.row()];n,a=contact_targets(rows,True);np.testing.assert_allclose(n,[[0,1]]);np.testing.assert_array_equal(a,[1])
 def test_avoidance_windows_do_not_claim_contact_evidence(self):
  _,active=contact_targets([self.row()],False);self.assertEqual(active.sum(),0)
 def test_inward_teacher_or_stale_contacts_are_not_escape_labels(self):
  row=self.row();row['action']=[0,-.6];self.assertEqual(contact_targets([row],True)[1].sum(),0)
  row=self.row();row['contactAge']=1;self.assertEqual(contact_targets([row],True)[1].sum(),0)
 def test_gradient_pushes_out_of_wall_and_teacher_loss_is_zero(self):
  pred=torch.tensor([[0.,-.35]],requires_grad=True);target=torch.tensor([[0.,.6]]);normal=torch.tensor([[0.,1.]])
  loss=separation_loss(pred,target,normal);loss.backward();self.assertLess(pred.grad[0,1].item(),0);self.assertEqual(separation_loss(target,target,normal).item(),0)
 def test_no_physics_or_parameter_mutation(self):
  pred=torch.tensor([[0.,-.35]],requires_grad=True);original=pred.detach().clone();separation_loss(pred,torch.tensor([[0.,.6]]),torch.tensor([[0.,1.]])).backward();self.assertTrue(torch.equal(pred,original))

if __name__=='__main__':unittest.main()
