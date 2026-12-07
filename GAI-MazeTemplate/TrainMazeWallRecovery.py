"""Exactly one 10k-transition round. Further rounds require the physical stage gate."""
if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    import torch,yaml
    index=int(sys.argv.pop(1));root=Path(f'Diagnostics/WallRecovery10k/round{index}')
    plan=json.loads((root/'authorization.json').read_text())
    assert plan['authorized'] and not plan['consumed'] and plan['additional_steps']==10000
    if index>1:
        receipt=json.loads(Path(f'Diagnostics/WallRecovery10k/round{index-1}/comparison.json').read_text())
        assert receipt['extension_gate']['extend'], 'No measured preserved improvement'
    for p,h in plan['source_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    run=f'MazeWallRecovery10k_{index:02}'
    assert sys.argv[1]=='config/MazeWallRecovery.yaml' and '--run-id='+run in sys.argv
    assert not Path('results',run).exists()
    assert not any(x.startswith(('--resume','--initialize-from','--force')) for x in sys.argv)
    config=yaml.safe_load(Path(sys.argv[1]).read_text());assert config['behaviors']['MazePurePolicy']['max_steps']==10000
    torch.set_num_threads(2)
    parent=torch.load(plan['parent_checkpoint'],weights_only=False)
    assert int(parent['global_step']['_GlobalSteps__global_step'])==10000
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    import mlagents.trainers.torch_entities.components.bc.module as bc
    import MazeWallDemonstrations as demos
    demos.RUN_ROOT=root;bc.demo_to_buffer=demos.load;bc.BCModule.update=demos.update
    create=PPOTrainer.create_policy
    def child(self,*args,**kwargs):
        p=create(self,*args,**kwargs);p.actor.load_state_dict(parent['Policy'],strict=True)
        torch.save(p.actor.state_dict(),root/'initial-policy.pt');return p
    PPOTrainer.create_policy=child
    init=TorchPPOOptimizer.__init__
    def child_optimizer(self,*args,**kwargs):
        init(self,*args,**kwargs);self.critic.load_state_dict(parent['Optimizer:critic'],strict=True)
    TorchPPOOptimizer.__init__=child_optimizer
    update=TorchPPOOptimizer.update
    def audit(self,*args,**kwargs):
        old=[x.detach().clone() for x in self.policy.actor.parameters()];stats=update(self,*args,**kwargs)
        with (root/'ppo-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),actor_changed=any(not torch.equal(a,b) for a,b in zip(old,self.policy.actor.parameters()))))+'\n')
        return stats
    TorchPPOOptimizer.update=audit
    from MazeExactBudget import install
    install()
    from mlagents.trainers.learn import main
    main()
