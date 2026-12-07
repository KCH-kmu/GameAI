if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    import torch
    i=int(sys.argv.pop(1));assert 1<=i<=5
    root=Path(f'Diagnostics/HumanGrowth100k/round{i}')
    plan=json.loads(Path('Diagnostics/HumanGrowth100k/plan.json').read_text())
    assert plan['total_additional_steps']==100000 and plan['continue_despite_intermediate_regression']
    assert sys.argv[1]==f'config/MazeHumanGrowth{i}.yaml' and '--run-id=MazeHumanGrowth100k' in sys.argv
    for p,h in plan['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    assert not (root/'completed.json').exists()
    if i>1:
        assert '--resume' in sys.argv
        prior=json.loads(Path('results/MazeHumanGrowth100k/MazePurePolicy/step-audit.json').read_text())
        assert prior['accepted_transitions']==(i-1)*20000
    else:assert not Path('results/MazeHumanGrowth100k').exists()
    torch.set_num_threads(2)
    parent=torch.load(plan['parent'] if i==1 else 'results/MazeHumanGrowth100k/MazePurePolicy/checkpoint.pt',weights_only=False)
    actor=parent['Policy'];critic=parent['Optimizer:critic']
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    import mlagents.trainers.torch_entities.components.bc.module as bc
    import MazeHumanDemonstrations as demo
    demo.RUN_ROOT=root;bc.demo_to_buffer=demo.load;bc.BCModule.update=demo.update
    create=PPOTrainer.create_policy
    def child(self,*args,**kwargs):
        p=create(self,*args,**kwargs);p.actor.load_state_dict(actor,strict=True)
        # Train direction/speed throughout the policy; keep sampling noise unchanged.
        p.actor.action_model._continuous_distribution.log_sigma.requires_grad_(False)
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
    budget.install()
    add=PPOTrainer.add_policy
    def restore_stage(self,*args,**kwargs):
        result=add(self,*args,**kwargs)
        budget.ensure_audit(self);self.maze_audit['limit']=i*20000
        if self.optimizer.bc_module:
            previous=sum(len(p.read_text().splitlines()) for j in range(1,i) for p in Path(f'Diagnostics/HumanGrowth100k/round{j}').glob('bc-updates.jsonl'))
            self.optimizer.bc_module.human_calls=previous
        budget.write_audit(self)
        return result
    PPOTrainer.add_policy=restore_stage
    from mlagents.trainers.learn import main
    main()
