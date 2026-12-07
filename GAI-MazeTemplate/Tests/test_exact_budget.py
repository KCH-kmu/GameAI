import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import MazeExactBudget as budget
from mlagents.trainers.trajectory import Trajectory
def trajectory(n):
    return Trajectory([NS(obs=[np.array([i])],group_status=[],done=False) for i in range(n)],[np.array([n])],[],'agent','MazePurePolicy')
class ExactBudgetTests(unittest.TestCase):
    def test_atomic_ledger_retries_transient_windows_file_lock(self):
        real_replace=budget.os.replace;attempts=[]
        def locked_then_available(src,dst):
            attempts.append(1)
            if len(attempts)<3:raise PermissionError('transient lock')
            return real_replace(src,dst)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'audit.json'
            with patch.object(budget.os,'replace',locked_then_available),patch.object(budget.time,'sleep'):
                budget.atomic_json(path,{'accepted_transitions':0})
            self.assertEqual(json.loads(path.read_text())['accepted_transitions'],0)
            self.assertEqual(len(attempts),3)
    def test_checkpoint_roundtrip_preserves_buffer_and_optimizer_and_verifies_step(self):
        from collections import defaultdict
        from mlagents.trainers.buffer import AgentBuffer,BufferKey
        from mlagents.torch_utils import torch
        with tempfile.TemporaryDirectory() as root:
            model=torch.nn.Linear(2,2);opt=torch.optim.Adam(model.parameters())
            model(torch.ones(1,2)).sum().backward();opt.step()
            b=AgentBuffer();b[BufferKey.ENVIRONMENT_REWARDS].extend([1.,2.])
            f=NS(get_step=10001,get_max_steps=100000,brain_name='Maze',model_saver=NS(model_path=root),update_buffer=b,
                collected_rewards={'environment':defaultdict(lambda:0,{'a':2.})},optimizer=NS(bc_module=NS(optimizer=opt)))
            def checkpoint(obj):
                state={'global_step':{'_GlobalSteps__global_step':torch.tensor([10001])}}
                for name in ['Maze-10001.pt','checkpoint.pt']:torch.save(state,Path(root)/name)
                (Path(root)/'Maze-10001.onnx').write_bytes(b'export-placeholder')
                return NS(steps=10001)
            with patch.object(budget,'_checkpoint',checkpoint):budget.verified_checkpoint(f)
            extra=torch.load(Path(root)/'recovery-10001.pt',weights_only=False)
            self.assertEqual(list(extra['update_buffer'][BufferKey.ENVIRONMENT_REWARDS]),[1.,2.])
            self.assertTrue(extra['bc_optimizer']['state'])
            self.assertEqual(extra['collected_rewards']['environment']['a'],2.)
            self.assertTrue(f.maze_audit['checkpoints'][0]['verified'])
    def test_partial_trajectory_bootstraps_at_correct_next_state(self):
        original=trajectory(128)
        selected,dropped=budget.bounded_trajectory(original,17)
        self.assertEqual(len(selected.steps),17);self.assertEqual(dropped,111)
        self.assertEqual(selected.next_obs[0][0],17)
        self.assertFalse(selected.steps[-1].done)
        self.assertEqual(len(original.steps),128)
    def test_exhausted_budget_rejects_whole_queued_trajectory(self):
        self.assertEqual(budget.bounded_trajectory(trajectory(128),0),(None,128))
    def test_final_queued_batch_stops_exactly_and_flushes_before_save(self):
        class Fake:
            _step=99990;get_max_steps=100000;is_training=True
            @property
            def get_step(self):return self._step
            def _update_policy(self):
                self.flushed=self.update_buffer.num_experiences;self.update_buffer.num_experiences=0
            def _checkpoint(self):
                self.saved_step=self.get_step;self.saved_after_flush=self.update_buffer.num_experiences==0
        with tempfile.TemporaryDirectory() as root:
            f=Fake();f.model_saver=NS(model_path=root);f.hyperparameters=NS(batch_size=512);f.update_buffer=NS(num_experiences=0)
            def process(obj,t):obj._step+=len(t.steps);obj.update_buffer.num_experiences+=len(t.steps)
            def advance(obj):
                budget.exact_process(obj,trajectory(128));budget.exact_process(obj,trajectory(128))
            with patch.object(budget,'_process',process),patch.object(budget,'_advance',advance):budget.exact_advance(f)
            self.assertEqual(f.get_step,100000);self.assertFalse(f.is_training)
            self.assertEqual(f.flushed,10);self.assertTrue(f.saved_after_flush)
            self.assertEqual(f.hyperparameters.batch_size,512)
            audit=json.loads((Path(root)/'step-audit.json').read_text())
            self.assertEqual(audit['accepted_transitions'],100000)
            self.assertEqual(audit['discarded_queued_transitions'],246)
