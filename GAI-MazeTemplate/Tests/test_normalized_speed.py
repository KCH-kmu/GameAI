import unittest,torch,numpy as np
from types import SimpleNamespace
from TrainMazeNormalizedSpeed import add_speed_head,speed_update
from MazeOrbitDemonstrations import orbit_demo_to_buffer
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import SimpleActor
class NormalizedSpeedTests(unittest.TestCase):
 def test_identity_initialization_and_only_speed_changes(self):
    torch.set_num_threads(2)
    spec,b=orbit_demo_to_buffer('Demonstrations/OrbitSuccess',1);b.shuffle(1)
    actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
    saved=torch.load('results/MazeOrbitStable_01/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'];actor.load_state_dict(saved)
    mu=actor.action_model._continuous_distribution.mu;x=torch.randn(256,256);before=mu(x).detach()
    add_speed_head(actor);actor.action_model._deterministic=True
    scaled=actor.action_model._continuous_distribution.mu
    torch.testing.assert_close(scaled(x),before,rtol=0,atol=0)
    obj=SimpleNamespace(policy=SimpleNamespace(actor=actor),optimizer=torch.optim.Adam(actor.parameters(),lr=.0001))
    out=speed_update(obj,b.make_mini_batch(0,512),512);self.assertTrue(np.isfinite(out['loss']))
    for k,v in saved.items():torch.testing.assert_close(actor.state_dict()[k],v,rtol=0,atol=0)
    after=scaled(x).detach();cross=before[:,0]*after[:,1]-before[:,1]*after[:,0]
    self.assertLess(cross.abs().max().item(),1e-5)
    gain=after.norm(dim=1)/before.norm(dim=1).clamp(min=1e-8)
    self.assertTrue(torch.all((gain>=.85)&(gain<=1.15)))
    self.assertTrue(any('speed_head' in n and p.grad is not None for n,p in actor.named_parameters()))
    self.assertTrue(all('speed_head' in n for n,p in actor.named_parameters() if p.requires_grad))
