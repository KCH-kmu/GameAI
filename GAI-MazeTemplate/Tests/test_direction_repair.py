import unittest,torch,numpy as np
from types import SimpleNamespace
from TrainMazeDirectionRepair import add_direction_head,repair_update,focus_samples,PRIOR_RUN
from MazeOrbitDemonstrations import orbit_demo_to_buffer
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import SimpleActor
from mlagents.trainers.trajectory import ObsUtil
class DirectionRepairTests(unittest.TestCase):
 def test_direction_update_keeps_speed_base_variance_and_observations(self):
    torch.set_num_threads(2);spec,b=orbit_demo_to_buffer('Demonstrations/OrbitSuccess',1);b.shuffle(1);batch=b.make_mini_batch(0,512)
    original=np.asarray(batch[ObsUtil.get_name_at(1)]).copy()
    actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec);add_direction_head(actor)
    saved=torch.load(f'results/{PRIOR_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy'];actor.load_state_dict(saved,strict=False);actor.action_model._deterministic=True
    obj=SimpleNamespace(policy=SimpleNamespace(actor=actor),optimizer=torch.optim.Adam(actor.parameters(),lr=.00005))
    out=repair_update(obj,batch,512);self.assertTrue(np.isfinite(out['loss']))
    np.testing.assert_array_equal(original,np.asarray(batch[ObsUtil.get_name_at(1)]))
    for k,v in saved.items():torch.testing.assert_close(actor.state_dict()[k],v,rtol=0,atol=0)
    obs=[torch.tensor(np.asarray(batch[ObsUtil.get_name_at(i)]),dtype=torch.float32) for i in range(2)]
    with torch.no_grad():
      x=obj.repair_reference.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor
      y=actor.get_action_and_stats(obs,sequence_length=1)[0].continuous_tensor
    torch.testing.assert_close(x.norm(dim=1),y.norm(dim=1),rtol=1e-5,atol=1e-6)
    self.assertTrue((x-y).abs().max()>0)
    angle=torch.atan2(x[:,0]*y[:,1]-x[:,1]*y[:,0],(x*y).sum(1)).abs()
    self.assertLessEqual(angle.max().item(),.040001)
 def test_floor_edge_excluded_from_repair_labels(self):
    v=torch.zeros(2,14);v[:,2:4]=torch.tensor([11.984,10.5])/30;v[:,6:]=1;v[1,6]=0
    self.assertEqual(focus_samples([None,v]).tolist(),[True,False])
