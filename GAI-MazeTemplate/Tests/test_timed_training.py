import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
import TrainMazeOrbit as orbit
from MazeOrbitDemonstrations import orbit_demo_to_buffer
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import SimpleActor

class TimedTrainingTests(unittest.TestCase):
    def test_mean_can_learn_and_retention_uses_latest_policy(self):
        spec,b=orbit_demo_to_buffer('Demonstrations/OrbitSuccess',1)
        batch=b.make_mini_batch(0,512)
        actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
        state=torch.load('results/MazeOrbitStable_01/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy']
        actor.load_state_dict(state);actor.action_model._deterministic=True
        obj=SimpleNamespace(policy=SimpleNamespace(actor=actor),optimizer=torch.optim.Adam(actor.parameters(),lr=.0001),current_lr=.0001)
        orbit.split_groups(obj)
        with patch.object(orbit,'REFERENCE_RUN','MazeOrbitStable_01'),patch.object(orbit,'TARGET_ENV_STD',.003):
            result=orbit.augmented_update(obj,batch,512)
        self.assertTrue(np.isfinite(result['loss']))
        mean_keys=[k for k in state if k!=orbit.SIGMA_KEY]
        self.assertTrue(any(not torch.equal(state[k],actor.state_dict()[k]) for k in mean_keys))
        self.assertTrue(all(torch.equal(state[k],obj.orbit_reference.state_dict()[k]) for k in state))
        self.assertTrue(all(p.requires_grad for name,p in actor.named_parameters() if name.startswith('network_body.') or '.mu.' in name))
