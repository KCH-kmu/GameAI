import unittest
from types import SimpleNamespace as NS
import torch
from TrainMazeRobust import freeze_mean,variance_update,SIGMA_KEY
from MazeAlignedDemonstrations import aligned_demo_to_buffer
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import SimpleActor
from pathlib import Path
class RobustTrainingTests(unittest.TestCase):
    def test_only_nonzero_variance_changes_in_real_actor(self):
        spec,_=aligned_demo_to_buffer(str(next(Path('Demonstrations/LateSuccess').glob('*.demo'))),1)
        actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
        actor.load_state_dict(torch.load('results/MazeLate_01/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'])
        freeze_mean(actor);before={k:v.clone() for k,v in actor.state_dict().items()}
        obj=NS(policy=NS(actor=actor),optimizer=torch.optim.Adam(actor.parameters(),lr=.00005))
        variance_update(obj,None,0)
        for k,v in actor.state_dict().items():
            if k==SIGMA_KEY:
                self.assertTrue(torch.all(v.exp()>0));self.assertTrue(torch.all(v<before[k]))
            else:self.assertTrue(torch.equal(v,before[k]),k)
        self.assertEqual([n for n,p in actor.named_parameters() if p.requires_grad],[SIGMA_KEY])
