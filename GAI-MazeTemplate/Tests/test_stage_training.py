import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import MazeStageTraining as stage


class StageTrainingTests(unittest.TestCase):
    def evaluation(self, scores=(1., 1.), drift=0., segments=(1., 1.)):
        return torch.tensor(scores), drift, torch.tensor(segments), torch.tensor([1., 1.])

    def test_individual_start_regression_is_not_hidden_by_average(self):
        self.assertFalse(stage.retention_passed(self.evaluation(), self.evaluation((.5, 1.1))))

    def test_segment_and_cumulative_anchor_are_protected(self):
        self.assertFalse(stage.retention_passed(self.evaluation(), self.evaluation(segments=(.5, 1.1))))
        self.assertFalse(stage.retention_passed(self.evaluation(), self.evaluation(drift=.021)))
        self.assertFalse(stage.retention_passed(self.evaluation(), self.evaluation(drift=float('nan'))))
        self.assertTrue(stage.retention_passed(self.evaluation(), self.evaluation()))

    def test_missing_or_wrong_candidate_evidence_fails(self):
        self.assertFalse(stage.physical_receipt_passed({}, 'parent', 'candidate'))
        self.assertFalse(stage.physical_receipt_passed(dict(parent_digest='parent', candidate_digest='candidate',same_states_and_noise=True), 'parent', 'candidate'))

    def test_rollback_restores_actor_critic_adam_and_rng(self):
        # Dummy modules only. No training model loaded; no optimizer.step called.
        actor=torch.nn.Linear(2,2); critic=torch.nn.Linear(2,1)
        opt=torch.optim.Adam(list(actor.parameters())+list(critic.parameters()))
        guard=SimpleNamespace(evaluate_focused=lambda _:self.evaluation())
        wrapper=SimpleNamespace(policy=SimpleNamespace(actor=actor),critic=critic,optimizer=opt,
            hyperparameters=SimpleNamespace(shared_critic=False),bc_module=object(),stage_guard=guard)
        old_a=stage.state_digest(actor.state_dict()); old_c=stage.state_digest(critic.state_dict())
        rng=torch.get_rng_state(); adam=deepcopy(opt.state_dict())
        def fake_update(optimizer,batch,count):
            self.assertTrue(any(p.requires_grad for p in actor.parameters()))
            with torch.no_grad(): actor.weight.add_(.001); critic.weight.add_(.002)
            opt.param_groups[0]['lr']=.8; torch.rand(3)
            return {}
        with tempfile.TemporaryDirectory() as d, patch.object(stage,'ROOT',Path(d)):
            with self.assertRaisesRegex(RuntimeError,'physical validation'):
                stage.guarded_reward_update(fake_update,wrapper,None,1)
            self.assertEqual(len(list(Path(d).rglob('proposal.pt'))),1)
        self.assertEqual(old_a,stage.state_digest(actor.state_dict()))
        self.assertEqual(old_c,stage.state_digest(critic.state_dict()))
        self.assertEqual(adam,opt.state_dict());self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_exception_also_rolls_back(self):
        actor=torch.nn.Linear(1,1);critic=torch.nn.Linear(1,1)
        wrapper=SimpleNamespace(policy=SimpleNamespace(actor=actor),critic=critic,
            optimizer=torch.optim.Adam(actor.parameters()),hyperparameters=SimpleNamespace(shared_critic=False),
            bc_module=object(),stage_guard=SimpleNamespace(evaluate_focused=lambda _:self.evaluation()))
        digest=stage.state_digest(actor.state_dict())
        def fail(*args):
            with torch.no_grad():actor.weight.add_(1)
            raise ValueError('injected')
        with self.assertRaises(ValueError):stage.guarded_reward_update(fail,wrapper,None,1)
        self.assertEqual(digest,stage.state_digest(actor.state_dict()))

    def test_training_remains_blocked(self):
        with tempfile.TemporaryDirectory() as d, patch.object(stage,'ROOT',Path(d)):
            (Path(d)/'readiness.json').write_text(json.dumps(dict(ready_for_training=False)))
            with self.assertRaisesRegex(RuntimeError,'no training started'):stage.require_stage_readiness()

if __name__=='__main__':unittest.main()
