import unittest
import numpy as np
from MazeLateDemonstrations import late_demo_to_buffer,late_quotas,KIND_KEY
from MazeSharedDemonstrations import SPAWN_KEY,PRESERVE_KEY
class LateTrainingTests(unittest.TestCase):
    def test_balanced_quotas_reserve_latest_spawn8_and_late_corrections(self):
        for s in range(1,9):self.assertEqual(sum(n for _,n in late_quotas(s)),12288)
        spec,b=late_demo_to_buffer('Demonstrations/LateSuccess',1);b.shuffle(1)
        sp=np.asarray(b[SPAWN_KEY]);kind=np.asarray(b[KIND_KEY]);keep=np.asarray(b[PRESERVE_KEY])
        for s in [1,3]:self.assertEqual(int(((sp==s)&(kind==4)).sum()),6144)
        self.assertEqual(int(keep[sp==8].sum()),4096)
        self.assertEqual(int(((sp==8)&(kind==3)).sum()),2048)
        self.assertEqual([o.shape for o in spec.observation_specs],[(250,),(14,)])
    def test_real_corrective_batch_updates_policy_without_training_reference(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from mlagents.torch_utils import torch
        from mlagents.trainers.settings import NetworkSettings
        from mlagents.trainers.torch_entities.networks import SimpleActor
        import TrainMazeShared as shared
        spec,b=late_demo_to_buffer('Demonstrations/LateSuccess',1);b.shuffle(1)
        actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
        base='results/MazeJunction_01/MazePurePolicy/checkpoint.pt'
        actor.load_state_dict(torch.load(base,weights_only=False)['Policy']);actor.action_model._deterministic=True
        obj=NS(policy=NS(actor=actor,use_recurrent=False,behavior_spec=spec),optimizer=torch.optim.Adam(actor.parameters(),lr=.00005))
        params=[p for p in actor.parameters() if p.requires_grad];before=[p.detach().clone() for p in params]
        with patch.object(shared,'REFERENCE_CHECKPOINT',base):result=shared.source_update_batch(obj,b.make_mini_batch(0,512),512)
        self.assertTrue(np.isfinite(result['loss']))
        self.assertTrue(any(not torch.equal(old,p.detach()) for old,p in zip(before,params)))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in obj.maze_frozen_actor.parameters()))
