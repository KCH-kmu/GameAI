"""Fresh PPO policy and critic; authorized single 10k pilot, never deploys."""
if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    import torch,yaml
    root=Path('Diagnostics/StageScratch10k')
    plan=json.loads((root/'authorization.json').read_text())
    if not plan.get('authorized') or plan.get('consumed') or plan['max_steps']!=10000:raise SystemExit('No unconsumed 10k authorization')
    for p,h in plan['source_hashes'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise SystemExit('Stale scratch validation: '+p)
    if sys.argv[1]!='config/MazeStageScratch.yaml' or '--run-id=MazeStageScratch10k_01' not in sys.argv:raise SystemExit('Reviewed run/config required')
    if Path('results/MazeStageScratch10k_01').exists():raise SystemExit('Run exists; no budget replay')
    if any(x.startswith(('--resume','--initialize-from','--force')) for x in sys.argv):raise SystemExit('Fresh run only')
    cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
    for v in cfg['behaviors'].values():
        if v['max_steps']!=10000 or 'behavioral_cloning' in v or 'init_path' in v:raise SystemExit('Invalid fresh config')
    torch.set_num_threads(2)
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    create=PPOTrainer.create_policy
    def fresh(self,*a,**kw):
        policy=create(self,*a,**kw)
        if not all(p.requires_grad for n,p in policy.actor.named_parameters() if n.startswith(('network_body.','action_model.'))):raise RuntimeError('Frozen learned layers in scratch run')
        torch.save(policy.actor.state_dict(),root/'initial-policy.pt')
        return policy
    PPOTrainer.create_policy=fresh
    update=TorchPPOOptimizer.update
    def audited(self,*a,**kw):
        if self.bc_module is not None:raise RuntimeError('Demonstration module in scratch run')
        old=[p.detach().clone() for p in self.policy.actor.parameters()]
        stats=update(self,*a,**kw)
        changed=any(not torch.equal(x,p) for x,p in zip(old,self.policy.actor.parameters()))
        with (root/'updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),actor_changed=changed))+'\n')
        return stats
    TorchPPOOptimizer.update=audited
    from MazeExactBudget import install
    install()
    from mlagents.trainers.learn import main
    main()
