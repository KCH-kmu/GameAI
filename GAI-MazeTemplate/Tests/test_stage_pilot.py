import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import MazeStagePilot as pilot
from MazeStageTraining import state_digest

class StagePilotTests(unittest.TestCase):
    def make(self,violates):
        a=torch.nn.Linear(1,1);c=torch.nn.Linear(1,1);opt=torch.optim.Adam(list(a.parameters())+list(c.parameters()))
        evaluations=[0]
        def evaluate(_):
            evaluations[0]+=1
            score=2. if violates and evaluations[0]>1 else 1.
            return torch.tensor([score]),(.03 if violates and evaluations[0]>1 else 0.),torch.tensor([score]),torch.tensor([1.])
        wrapper=SimpleNamespace(policy=SimpleNamespace(actor=a,get_current_step=lambda:1024),critic=c,optimizer=opt,
            hyperparameters=SimpleNamespace(shared_critic=False),bc_module=object(),stage_guard=SimpleNamespace(evaluate_focused=evaluate),stage_attempts=0,stage_accepted=0)
        return wrapper,a,c
    def fake(self,opt,batch,n):
        for p in opt.policy.actor.parameters():
            p.grad=torch.ones_like(p)
            with torch.no_grad():p.add_(.01)
            opt.optimizer.state[p]={'step':torch.tensor(1.),'exp_avg':torch.ones_like(p),'exp_avg_sq':torch.ones_like(p)}
        with torch.no_grad():opt.critic.weight.add_(.02)
        return {}
    def test_rejected_actor_and_moments_restored_critic_retained(self):
        opt,a,c=self.make(True);old_a=state_digest(a.state_dict());old_c=state_digest(c.state_dict())
        with tempfile.TemporaryDirectory() as d,patch.object(pilot,'ROOT',Path(d)):
            pilot.pilot_update(self.fake,opt,None,1)
        self.assertEqual(state_digest(a.state_dict()),old_a);self.assertNotEqual(state_digest(c.state_dict()),old_c)
        self.assertEqual(opt.stage_accepted,0);self.assertEqual(opt.stage_attempts,1)
        self.assertTrue(all(p not in opt.optimizer.state for p in a.parameters()))
    def test_passing_actor_stays_only_in_candidate(self):
        opt,a,c=self.make(False);old=state_digest(a.state_dict())
        with tempfile.TemporaryDirectory() as d,patch.object(pilot,'ROOT',Path(d)):
            pilot.pilot_update(self.fake,opt,None,1)
            self.assertIn('"quarantined": true',(Path(d)/'updates.jsonl').read_text())
        self.assertNotEqual(state_digest(a.state_dict()),old);self.assertEqual(opt.stage_accepted,1)

if __name__=='__main__':unittest.main()
