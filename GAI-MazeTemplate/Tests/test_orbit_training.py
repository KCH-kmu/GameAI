import unittest
from types import SimpleNamespace as NS
import numpy as np,torch
from MazeOrbitDemonstrations import orbit_demo_to_buffer,orbit_quotas
from TrainMazeOrbit import augmented_update,split_groups
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import SimpleActor
class OrbitTrainingTests(unittest.TestCase):
 def test_real_augmented_batch_updates_policy_preserves_source_and_restores_optimizer(self):
    for s in range(1,9):self.assertEqual(sum(n for _,n in orbit_quotas(s)),12288)
    spec,b=orbit_demo_to_buffer('Demonstrations/OrbitSuccess',1);b.shuffle(1);batch=b.make_mini_batch(0,512)
    original=np.asarray(batch[ObsUtil.get_name_at(1)]).copy()
    actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
    actor.action_model._deterministic=True
    obj=NS(policy=NS(actor=actor),optimizer=torch.optim.Adam(actor.parameters(),lr=.0001),current_lr=.0001)
    split_groups(obj);before=[p.clone() for p in actor.parameters()]
    out=augmented_update(obj,batch,512)
    self.assertTrue(np.isfinite(out['loss']));np.testing.assert_array_equal(original,np.asarray(batch[ObsUtil.get_name_at(1)]))
    self.assertTrue(any(not torch.equal(x,p) for x,p in zip(before,actor.parameters())))
    self.assertEqual(len(obj.optimizer.param_groups),2)
    obj.optimizer.load_state_dict(obj.optimizer.state_dict())
