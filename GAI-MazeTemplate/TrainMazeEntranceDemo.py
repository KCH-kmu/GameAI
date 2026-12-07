"""Continue the new scratch policy for exactly 10k transitions, plus bounded prefix BC."""
if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    import torch,yaml
    root=Path('Diagnostics/EntranceDemo10k');plan=json.loads((root/'authorization.json').read_text())
    if not plan.get('authorized') or plan.get('consumed') or plan['additional_steps']!=10000:raise SystemExit('No unconsumed 10k authorization')
    for p,h in plan['source_hashes'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise SystemExit('Stale preflight: '+p)
    if len(sys.argv)<2 or sys.argv[1]!='config/MazeEntranceDemo.yaml' or '--run-id=MazeEntranceDemo10k_01' not in sys.argv:raise SystemExit('Reviewed run/config required')
    if Path('results/MazeEntranceDemo10k_01').exists():raise SystemExit('Run exists; no replay of budget')
    if any(x.startswith(('--resume','--initialize-from','--force')) for x in sys.argv):raise SystemExit('Fixed new-model parent only')
    config=yaml.safe_load(Path(sys.argv[1]).read_text())
    assert config['behaviors']['MazePurePolicy']['max_steps']==10000
    torch.set_num_threads(2)
    parent=torch.load('results/MazeStageScratch10k_01/MazePurePolicy/checkpoint.pt',weights_only=False)
    assert int(parent['global_step']['_GlobalSteps__global_step'])==10000
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    import mlagents.trainers.torch_entities.components.bc.module as bc
    from MazeEntranceDemonstrations import load_prefixes,entrance_bc_update
    bc.demo_to_buffer=load_prefixes;bc.BCModule.update=entrance_bc_update
    create=PPOTrainer.create_policy
    def create_child(self,*args,**kwargs):
        p=create(self,*args,**kwargs);p.actor.load_state_dict(parent['Policy'],strict=True)
        torch.save(p.actor.state_dict(),root/'initial-policy.pt');return p
    PPOTrainer.create_policy=create_child
    init=TorchPPOOptimizer.__init__
    def init_child(self,*args,**kwargs):
        init(self,*args,**kwargs);self.critic.load_state_dict(parent['Optimizer:critic'],strict=True)
    TorchPPOOptimizer.__init__=init_child
    update=TorchPPOOptimizer.update
    def audit(self,*args,**kwargs):
        old=[p.detach().clone() for p in self.policy.actor.parameters()]
        stats=update(self,*args,**kwargs)
        changed=any(not torch.equal(x,p) for x,p in zip(old,self.policy.actor.parameters()))
        with (root/'ppo-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),actor_changed=changed))+'\n')
        return stats
    TorchPPOOptimizer.update=audit
    from MazeExactBudget import install
    install()
    from mlagents.trainers.learn import main
    main()
