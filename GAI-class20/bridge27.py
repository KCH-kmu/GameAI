"""Frozen original approach + PPO/GAIL push with original-action retention.
Reference is the original23B_28, not the regressed Bridge26 candidate.
No installed ML-Agents files are modified.
"""
import copy
import torch
from bridge25 import BridgeTrainer,BridgePolicy
from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer,PPOSettings
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.buffer import BufferKey

class RetainedOptimizer(TorchPPOOptimizer):
    def __init__(self,policy,settings):
        super().__init__(policy,settings)
        self.reference=copy.deepcopy(policy.actor.core).eval()
        for p in self.reference.parameters():p.requires_grad_(False)
        self.anchor_sigma=.02
        self.anchor_strength=1.

    def retention(self,batch):
        actor=self.policy.actor
        device=next(actor.parameters()).device
        obs=torch.as_tensor(ObsUtil.from_buffer(batch,1)[0],dtype=torch.float32,device=device)
        mem=torch.as_tensor(batch[BufferKey.MEMORY],dtype=torch.float32,device=device).reshape(-1,1,1)
        mask=torch.as_tensor(batch[BufferKey.MASKS],dtype=torch.float32,device=device)
        current=actor.core(obs,mem)
        with torch.no_grad():reference=self.reference(obs,mem)
        valid=mask*current[-1].reshape(-1)
        # KL of equal fixed-variance Gaussian means in ENVIRONMENT action units.
        kl=(current[2]-reference[2]).square().sum(1)/(2*self.anchor_sigma**2)
        return (kl*valid).sum()/valid.sum().clamp(min=1),valid.mean()

    def update(self,batch,num_sequences):
        # Add the retention gradient to the SAME Adam step as the PPO gradient.
        # The stock update zeroes gradients, backprops PPO, then calls this hook.
        anchor,fraction=self.retention(batch)
        real_step=self.optimizer.step
        def combined_step(*args,**kwargs):
            (self.anchor_strength*anchor).backward()
            return real_step(*args,**kwargs)
        self.optimizer.step=combined_step
        try:stats=super().update(batch,num_sequences)
        finally:self.optimizer.step=real_step
        stats['Retention/PushMeanKL']=float(anchor.detach())
        stats['Retention/PushSampleFraction']=float(fraction)
        return stats

class RetainedTrainer(BridgeTrainer):
    def create_policy(self,parsed_behavior_id,behavior_spec):
        policy=super().create_policy(parsed_behavior_id,behavior_spec)
        for p in policy.actor.core.approach.parameters():p.requires_grad_(False)
        return policy
    def create_optimizer(self):return RetainedOptimizer(self.policy,self.trainer_settings)

def register():
    from mlagents.plugins import all_trainer_types,all_trainer_settings
    all_trainer_types['bridge27ppo']=RetainedTrainer
    all_trainer_settings['bridge27ppo']=PPOSettings

if __name__=='__main__':
    import sys
    if '--train-bridge27' not in sys.argv:raise SystemExit('No training: explicit --train-bridge27 required')
    sys.argv.remove('--train-bridge27');register()
    from mlagents.trainers.learn import main
    main()
