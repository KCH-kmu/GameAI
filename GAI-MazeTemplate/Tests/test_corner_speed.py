import unittest,json,torch,numpy as np
from pathlib import Path
from types import SimpleNamespace
from TrainMazeCornerSpeed import protected_samples,corner_update
from TrainMazeNormalizedSpeed import add_speed_head
from MazeOrbitDemonstrations import orbit_demo_to_buffer
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import SimpleActor
from mlagents.trainers.trajectory import ObsUtil
class CornerSpeedTests(unittest.TestCase):
 def test_known_failure_regions_are_training_protected(self):
    vector=torch.zeros(3,14);vector[:,6:]=1
    vector[:,:]=vector.clone();vector[:,2:4]=torch.tensor([[-12,-5.5],[-12,-10.9],[25,25]],dtype=torch.float32)/30
    geometry=json.loads(Path('Diagnostics/normalized-map-geometry.json').read_text())
    mask=protected_samples([None,vector],geometry)
    self.assertTrue(mask[0]);self.assertTrue(mask[1]);self.assertFalse(mask[2])
 def test_update_preserves_base_and_source_observations(self):
    torch.set_num_threads(2);spec,b=orbit_demo_to_buffer('Demonstrations/OrbitSuccess',1);b.shuffle(1);batch=b.make_mini_batch(0,512)
    original=np.asarray(batch[ObsUtil.get_name_at(1)]).copy()
    actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec);add_speed_head(actor)
    saved=torch.load('results/MazeNormalizedSpeed_01/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'];actor.load_state_dict(saved);actor.action_model._deterministic=True
    obj=SimpleNamespace(policy=SimpleNamespace(actor=actor),optimizer=torch.optim.Adam(actor.parameters(),lr=.00005))
    out=corner_update(obj,batch,512);self.assertTrue(np.isfinite(out['loss']))
    np.testing.assert_array_equal(original,np.asarray(batch[ObsUtil.get_name_at(1)]))
    for k,v in saved.items():
        if '.speed_head.' not in k:torch.testing.assert_close(actor.state_dict()[k],v,rtol=0,atol=0)
    self.assertTrue(any(not torch.equal(actor.state_dict()[k],v) for k,v in saved.items() if '.speed_head.' in k))
