if __name__=='__main__':
    import sys,json,hashlib,copy
    from pathlib import Path
    import torch
    i=int(sys.argv.pop(1));assert 1<=i<=5;torch.set_num_threads(2)
    root=Path(f'Diagnostics/IntegratedGrowth/round{i}');root.mkdir(exist_ok=True,parents=True)
    plan=json.loads(Path('Diagnostics/IntegratedGrowth/plan.json').read_text())
    assert sys.argv[1]==f'config/MazeIntegrated{i}.yaml' and '--run-id=MazeIntegratedGrowth' in sys.argv
    assert not (root/'completed.json').exists()
    for p,h in plan['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    if i>=4:assert json.loads(Path('Diagnostics/IntegratedGrowth/extension-gate.json').read_text())['extend']
    checkpoint=Path('results/MazeIntegratedGrowth/MazePurePolicy/checkpoint.pt')
    if i>1:
        assert '--resume' in sys.argv
        audit=json.loads(checkpoint.with_name('step-audit.json').read_text());assert audit['accepted_transitions']==(i-1)*20000
    else:assert not checkpoint.parent.exists()
    from MazeIntegratedPolicy import make_policy,BASE
    template=make_policy();template.actor.load_state_dict(torch.load(plan['initial_weights'],weights_only=False));reference=copy.deepcopy(template.actor)
    for p in reference.parameters():p.requires_grad_(False)
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    import mlagents.trainers.torch_entities.components.bc.module as bc
    import MazeIntegratedDemonstrations as demo
    demo.RUN_ROOT=root;demo.REFERENCE=reference;bc.demo_to_buffer=demo.load;bc.BCModule.update=demo.update
    create=PPOTrainer.create_policy
    def child(self,*args,**kwargs):
        p=create(self,*args,**kwargs);p.actor=copy.deepcopy(template.actor);p.m_size=p.actor.memory_size
        return p
    PPOTrainer.create_policy=child
    init=TorchPPOOptimizer.__init__
    def opt(self,*args,**kwargs):
        init(self,*args,**kwargs)
        if i==1:self.critic.load_state_dict(torch.load(BASE,weights_only=False)['Optimizer:critic'],strict=True)
    TorchPPOOptimizer.__init__=opt
    update=TorchPPOOptimizer.update
    def tracked(self,*args,**kwargs):
        before=[p.detach().clone() for p in self.policy.actor.parameters() if p.requires_grad];stats=update(self,*args,**kwargs)
        with (root/'ppo-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),actor_changed=any(not torch.equal(a,b) for a,b in zip(before,[p for p in self.policy.actor.parameters() if p.requires_grad]))))+'\n')
        return stats
    TorchPPOOptimizer.update=tracked
    import MazeExactBudget as budget
    budget.install();add=PPOTrainer.add_policy
    def setup(self,*args,**kwargs):
        value=add(self,*args,**kwargs);budget.ensure_audit(self);self.maze_audit['limit']=i*20000
        if i==plan.get('reset_actor_at_round'):
            self.policy.actor.load_state_dict(torch.load(plan['initial_weights'],weights_only=False),strict=True)
            for p in self.policy.actor.parameters():
                if p.requires_grad:self.optimizer.optimizer.state.pop(p,None)
            if self.optimizer.bc_module:self.optimizer.bc_module.optimizer.state.clear()
            (root/'actor-reset.json').write_text(json.dumps(dict(source=plan['initial_weights'],accepted_steps_before_reset=int(self.get_step),reason='Round1 failed rollout preservation; retain experiment step ledger and critic, reset only candidate actor/actor optimizer'),indent=2))
        if self.optimizer.bc_module:self.optimizer.bc_module.integration_calls=sum(len(p.read_text().splitlines()) for j in range(1,i) for p in Path(f'Diagnostics/IntegratedGrowth/round{j}').glob('bc-updates.jsonl'))
        budget.write_audit(self);torch.save(self.policy.actor.state_dict(),root/'initial-policy.pt');return value
    PPOTrainer.add_policy=setup
    from mlagents.trainers.learn import main
    main()
