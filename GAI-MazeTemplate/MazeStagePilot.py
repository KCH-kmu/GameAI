"""Authorized 10000-step isolated candidate experiment; no deployment on import/run.

The completed Pilot10k remains immutable evidence of the old MSE gate. Future
isolated proposals use only finite/action-size checks, not MSE monotonicity.
Physical outcome validation is mandatory for promotion/extension.
"""
from copy import deepcopy
import json
from pathlib import Path
import torch
from MazeStageTraining import bounded_proposal, state_digest

ROOT=Path('Diagnostics/StageRecovery/Pilot10k')


def pilot_update(original, optimizer, batch, num_sequences):
    from MazeMatchedTraining import MatchedRecoveryData
    actor=optimizer.policy.actor
    if optimizer.hyperparameters.shared_critic or optimizer.bc_module is None:
        raise ValueError('Separate critic and preservation replay required')
    if not hasattr(optimizer,'stage_guard'):
        optimizer.stage_guard=MatchedRecoveryData(actor,optimizer.bc_module.demonstration_buffer)
        optimizer.stage_attempts=0;optimizer.stage_accepted=0
    guard=optimizer.stage_guard
    before=guard.evaluate_focused(actor)
    actor_state=deepcopy(actor.state_dict())
    critic_state=deepcopy(optimizer.critic.state_dict())
    adam_state=deepcopy(optimizer.optimizer.state_dict())
    actor_params=list(actor.parameters())
    actor_moments={p:deepcopy(optimizer.optimizer.state.get(p)) for p in actor_params}
    rng=torch.get_rng_state()
    try:
        stats=original(optimizer,batch,num_sequences)
        after=guard.evaluate_focused(actor)
        changed=state_digest(actor_state)!=state_digest(actor.state_dict())
        accepted=changed and bounded_proposal(before,after)
        gradient_norm=float(torch.stack([p.grad.square().sum() for p in actor_params if p.grad is not None]).sum().sqrt())
        if not accepted:
            actor.load_state_dict(actor_state)
            for p in actor_params:
                if actor_moments[p] is None:optimizer.optimizer.state.pop(p,None)
                else:optimizer.optimizer.state[p]=actor_moments[p]
                p.grad=None
        optimizer.stage_attempts+=1;optimizer.stage_accepted+=int(accepted)
        record=dict(attempt=optimizer.stage_attempts,accepted=bool(accepted),accepted_total=optimizer.stage_accepted,
            environment_step=int(optimizer.policy.get_current_step()),actor_gradient_norm=gradient_norm,
            proposal_changed_actor=changed,anchor_max=float(after[1]),
            worsened_objectives=torch.nonzero(after[0]>before[0]+1e-8).flatten().tolist(),
            before_objectives=before[0].tolist(),proposal_objectives=after[0].tolist(),
            worsened_segments=int((after[2]>torch.minimum(before[2],after[3])+1e-8).sum()),
            worst_segment_increase=float((after[2]-torch.minimum(before[2],after[3])).max()),
            quarantined=True,requires_physical_validation=True)
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'updates.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        stats.update({'Stage/Actor Attempts':float(optimizer.stage_attempts),'Stage/Accepted Actor Updates':float(optimizer.stage_accepted),'Stage/Actor Gradient Norm':gradient_norm})
        return stats
    except Exception:
        actor.load_state_dict(actor_state);optimizer.critic.load_state_dict(critic_state)
        optimizer.optimizer.load_state_dict(adam_state);optimizer.optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        raise


def install():
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    from MazeMatchedTraining import install as install_matched
    original=TorchPPOOptimizer.update
    original_init=TorchPPOOptimizer.__init__
    install_matched()
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        # Preserve the existing value estimate instead of restarting a random
        # critic in a short pilot; stage bonuses then adapt that estimate.
        state=torch.load('results/MazeOrbitStable_01/MazePurePolicy/checkpoint.pt',weights_only=False)
        self.critic.load_state_dict(state['Optimizer:critic'],strict=True)
    TorchPPOOptimizer.__init__=init
    TorchPPOOptimizer.update=lambda self,batch,num_sequences:pilot_update(original,self,batch,num_sequences)
    from mlagents.trainers.torch_entities.components.bc.module import BCModule
    BCModule.update=lambda self:{}

