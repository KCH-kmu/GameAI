import unittest
import numpy as np
from mlagents.torch_utils import torch
from MazeSharedDemonstrations import shared_demo_to_buffer,PRESERVE_KEY,SPAWN_KEY
from mlagents.trainers.trajectory import ObsUtil
from TrainMazeShared import source_preservation_loss

class SharedTrainingTests(unittest.TestCase):
    def test_floor_sampling_depends_on_observation_not_world_position(self):
        from MazeSharedDemonstrations import floor_weights
        obs=np.ones((20,14));obs[10,6]=0
        w=floor_weights(obs,np.ones(20,dtype=int))
        self.assertEqual(w[0],1)
        self.assertTrue(np.all(w[5:16]==48))
    def test_real_batch_updates_actor_and_freezes_reference(self):
        from types import SimpleNamespace as NS
        from mlagents.trainers.settings import NetworkSettings
        from mlagents.trainers.torch_entities.networks import SimpleActor
        from TrainMazeShared import source_update_batch
        spec,b=shared_demo_to_buffer('Demonstrations/FloorSuccess',1)
        b.shuffle(1)
        actor=SimpleActor(spec.observation_specs,NetworkSettings(hidden_units=256,num_layers=2),spec.action_spec)
        actor.action_model._deterministic=True
        obj=NS(policy=NS(actor=actor,use_recurrent=False,behavior_spec=spec),optimizer=torch.optim.Adam(actor.parameters(),lr=.0001))
        params=[p for p in actor.parameters() if p.requires_grad]
        before=[p.detach().clone() for p in params]
        result=source_update_batch(obj,b.make_mini_batch(0,512),512)
        self.assertTrue(np.isfinite(result['loss']))
        self.assertTrue(any(not torch.equal(old,p.detach()) for old,p in zip(before,params)))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in obj.maze_frozen_actor.parameters()))
    def test_retained_approach_is_protected_even_inside_repair_region(self):
        pred=torch.ones(2,2,requires_grad=True)
        source_preservation_loss(pred,torch.zeros(2,2),torch.tensor([1.,0.])).backward()
        self.assertGreater(pred.grad[0].sum().item(),0)
        self.assertEqual(pred.grad[1].sum().item(),0)
    def test_balanced_sources_survive_shuffle_without_becoming_observations(self):
        spec,b=shared_demo_to_buffer('Demonstrations/EdgeSuccess',1)
        self.assertEqual(b.num_experiences,65536)
        b.shuffle(1)
        sources=np.asarray(b[SPAWN_KEY]);keep=np.asarray(b[PRESERVE_KEY])
        for s in range(1,9):
            self.assertEqual(int((sources==s).sum()),8192)
            self.assertEqual(int(keep[sources==s].sum()),4096 if s<8 else 0)
        obs=np.asarray(b[ObsUtil.get_name_at(1)])
        shared=(obs[:,2]*30>23)&(obs[:,3]*30>-15)&(obs[:,3]*30<-8)
        self.assertGreater(int((shared&(sources==3)&(keep==1)).sum()),100)
        self.assertEqual([o.shape for o in spec.observation_specs],[(250,),(14,)])
        batch=b.make_mini_batch(0,512)
        self.assertEqual(len(batch[PRESERVE_KEY]),512)
