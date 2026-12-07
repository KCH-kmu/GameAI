if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    import torch
    i=int(sys.argv.pop(1));assert 1<=i<=5
    root=Path(f'Diagnostics/MemoryPilot/round{i}');plan=json.loads((root/'authorization.json').read_text());assert plan['authorized'] and not plan['consumed']
    assert not Path(f'results/MazeMemory_{i:02}').exists()
    assert '--run-id=MazeMemory_'+f'{i:02}' in sys.argv and sys.argv[1]=='config/MazeMemory.yaml'
    for p,h in plan['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    if i>1:assert json.loads(Path(f'Diagnostics/MemoryPilot/round{i-1}/comparison.json').read_text())['extension_gate']['preserved']
    torch.set_num_threads(2)
    actor=torch.load('Diagnostics/MemoryPilot/initial-policy.pt',weights_only=False) if i==1 else torch.load(f'results/MazeMemory_{i-1:02}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy']
    critic=torch.load('Diagnostics/MemoryPilot/initial-critic.pt',weights_only=False) if i==1 else torch.load(f'results/MazeMemory_{i-1:02}/MazePurePolicy/checkpoint.pt',weights_only=False)['Optimizer:critic']
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    import mlagents.trainers.torch_entities.components.bc.module as bc
    import MazeMemoryDemonstrations as demo
    demo.RUN_ROOT=root;bc.demo_to_buffer=demo.load;bc.BCModule.update=demo.update
    create=PPOTrainer.create_policy
    def child(self,*args,**kwargs):
        p=create(self,*args,**kwargs);p.actor.load_state_dict(actor,strict=True)
        # Learn incoming weights of new sensor/history features. Keep old path weights
        # and noise scale intact; actual closed-loop preservation still requires rollout.
        for name,param in p.actor.named_parameters():
            enabled=name=='network_body._body_endoder.seq_layers.0.weight';param.requires_grad_(enabled)
            if enabled:
                mask=torch.ones_like(param);mask[:,:264]=0;param.register_hook(lambda grad:grad*mask)
        torch.save(p.actor.state_dict(),root/'initial-policy.pt');return p
    PPOTrainer.create_policy=child
    init=TorchPPOOptimizer.__init__
    def opt(self,*args,**kwargs):init(self,*args,**kwargs);self.critic.load_state_dict(critic,strict=True)
    TorchPPOOptimizer.__init__=opt
    update=TorchPPOOptimizer.update
    def audit(self,*args,**kwargs):
        old=[p.detach().clone() for p in self.policy.actor.parameters()];stats=update(self,*args,**kwargs)
        with (root/'ppo-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),actor_changed=any(not torch.equal(a,b) for a,b in zip(old,self.policy.actor.parameters()))))+'\n')
        return stats
    TorchPPOOptimizer.update=audit
    import MazeExactBudget as budget
    ensure=budget.ensure_audit
    def ensure2k(self):ensure(self);self.maze_next_save=min(self.maze_next_save,2000) if not self.maze_audit['checkpoints'] else self.maze_next_save
    budget.ensure_audit=ensure2k;budget.install()
    from mlagents.trainers.learn import main
    main()
