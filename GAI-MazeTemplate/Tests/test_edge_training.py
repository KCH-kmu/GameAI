import unittest
import numpy as np
from mlagents.torch_utils import torch
from MazeBalancedDemonstrations import edge_weights
from TrainMazeEdge import preservation_loss

class EdgeTrainingTests(unittest.TestCase):
    def test_region_boost_preserves_existing_weights(self):
        o=np.zeros((3,14));o[:,2:4]=np.array([[25,-8],[-8,-5],[0,20]])/30
        np.testing.assert_array_equal(edge_weights(o,np.array([1,24,1]),'RetS01V00'),[48,24,6])
    def test_preservation_gradient_only_outside_repair_region(self):
        o=torch.zeros(2,14);o[0,2]=25/30;o[0,3]=-8/30
        predicted=torch.ones(2,2,requires_grad=True);reference=torch.zeros(2,2)
        preservation_loss(predicted,reference,o).backward()
        self.assertEqual(predicted.grad[0].abs().sum().item(),0)
        self.assertGreater(predicted.grad[1].sum().item(),0)
    def test_all_repair_rows_have_finite_zero_preservation_loss(self):
        o=torch.zeros(1,14);o[0,2]=25/30;o[0,3]=-8/30
        self.assertEqual(preservation_loss(torch.ones(1,2),torch.zeros(1,2),o).item(),0)
    def test_real_batch_updates_current_actor_but_freezes_reference(self):
        from types import SimpleNamespace as NS,MethodType
        from pathlib import Path
        from MazeAlignedDemonstrations import aligned_demo_to_buffer
        from mlagents.trainers.settings import NetworkSettings
        from mlagents.trainers.torch_entities.networks import SimpleActor
        from TrainMazeEdge import anchored_update_batch
        from TrainMazeBottleneck import calibrated_bc_loss
        spec,buf=aligned_demo_to_buffer(str(next(Path('Demonstrations/BottleneckSuccess').glob('*.demo'))),1)
        actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
        actor.action_model._deterministic=True
        obj=NS(policy=NS(actor=actor,use_recurrent=False,behavior_spec=spec),optimizer=torch.optim.Adam(actor.parameters(),lr=.0003))
        obj._behavioral_cloning_loss=MethodType(calibrated_bc_loss,obj)
        trainable=[p for p in actor.parameters() if p.requires_grad]
        before=[p.detach().clone() for p in trainable]
        result=anchored_update_batch(obj,buf.make_mini_batch(0,32),32)
        self.assertTrue(np.isfinite(result['loss']))
        self.assertTrue(any(not torch.equal(old,p.detach()) for old,p in zip(before,trainable)))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in obj.maze_frozen_actor.parameters()))
