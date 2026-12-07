"""Real reward-driven PPO. Frozen observation encoder, trainable direction/speed heads.
No demonstration overrides, no update rollback, no route controller, no external noise.
"""
import sys,json,copy
from pathlib import Path
import torch
from MazeScopedReplayData import read,save,sha,entries,job,C
R=Path('Diagnostics/FourStagePPO');RUN='MazeFourStagePPO_02'
torch.set_num_threads(2)
def prepare():
    import yaml
    from MazeScopedCorrection import policy
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05)
    torch.save(p.actor.state_dict(),R/'initial-policy.pt')
    save(R/'protocol.json',dict(round_steps=20000,initial_rounds=3,conditional_additional_rounds=2,initialization='accepted MazeScopedPreview equivalent',original_hash=sha('Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx'),noise='PPO native sampling; evaluations fixed, no external injected noise',demo_warmstart=True,new_demo_fitting=False,final_holdout_used=False,encoder_frozen=True,critic='fresh',deployment=False))
    for i in range(1,6):
        cfg=yaml.safe_load(Path('config/MazeStageScratch.yaml').read_text());b=cfg['behaviors']['MazePurePolicy'];b['max_steps']=i*20000;b['hyperparameters'].update(batch_size=256,buffer_size=1024,learning_rate=.00001,beta=.001);b.update(summary_freq=2000,keep_checkpoints=20,checkpoint_interval=10000)
        Path(f'config/MazeFourStage{i}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    plan(0)
def plan(i):
    model='Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx' if i==0 else f'Assets/AIG-Works/MazeProject/Models/MazeFourStage_{i*20}k.onnx'
    ee=entries(model,f'fourstage-r{i}',180000001,True)
    for e in ee:e['four_stage']=True
    job(f'fourstage-eval-{i}.json',[dict(run=f'fourstage/r{i}',expected=64,entries=ee)])
def train(i):
    assert read(R/'reward-audit.json')['passed'];assert read(R/'evaluation-0.json')['goals']==64
    if i>3:
        authorization=read(R/'continue-300k.json')
        assert authorization['authorized'] and 4<=i<=15 and i*20000<=authorization['target_environment_steps']
        assert read(Path('results')/RUN/'MazePurePolicy/step-audit.json')['accepted_transitions']==(i-1)*20000
    assert sha('Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx')==read(R/'protocol.json')['original_hash']
    folder=R/f'round{i}';folder.mkdir(exist_ok=True)
    assert not (folder/'ppo-updates.jsonl').exists(), 'Do not repeat a partially trained round'
    from MazeScopedCorrection import policy
    pretrained=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05)
    # Preserve encoder geometry used by learned support gates. Heads can change direction AND speed.
    for name,v in pretrained.actor.named_parameters():v.requires_grad_(name.startswith('action_model.') and 'log_sigma' not in name)
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    create=PPOTrainer.create_policy
    def initialized(self,*args,**kw):
        p=create(self,*args,**kw);p.actor=copy.deepcopy(pretrained.actor)
        save(folder/'parameters.json',dict(trainable=[n for n,v in p.actor.named_parameters() if v.requires_grad],count=sum(v.numel() for v in p.actor.parameters() if v.requires_grad)))
        return p
    PPOTrainer.create_policy=initialized
    update=TorchPPOOptimizer.update
    def audited(self,*args,**kw):
        before={n:v.detach().clone() for n,v in self.policy.actor.named_parameters() if v.requires_grad};stats=update(self,*args,**kw)
        changed=any(not torch.equal(before[n],v) for n,v in self.policy.actor.named_parameters() if n in before)
        with (folder/'ppo-updates.jsonl').open('a') as f:f.write(json.dumps(dict(step=int(self.policy.get_current_step()),actor_changed=changed,stats={k:float(v) for k,v in stats.items()}))+'\n')
        return stats
    TorchPPOOptimizer.update=audited
    import MazeExactBudget as budget
    budget.install();add=PPOTrainer.add_policy
    def restore(self,*a,**kw):
        result=add(self,*a,**kw);budget.ensure_audit(self);self.maze_audit['limit']=i*20000;budget.write_audit(self);return result
    PPOTrainer.add_policy=restore
    sys.argv=[sys.argv[0],f'config/MazeFourStage{i}.yaml',f'--run-id={RUN}','--base-port=5004','--timeout-wait=300','--seed=712']+(['--resume'] if i>1 else [])
    from mlagents.trainers.learn import main
    main()
def checkpoint(i):
    from MazeScopedCorrection import policy,export_policy
    path=Path('results')/RUN/'MazePurePolicy';audit=read(path/'step-audit.json');assert audit['accepted_transitions']==i*20000
    ck=torch.load(path/'checkpoint.pt',weights_only=False);assert int(ck['global_step']['_GlobalSteps__global_step'])==i*20000
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05);p.actor.load_state_dict(ck['Policy']);export_policy(p,f'Assets/AIG-Works/MazeProject/Models/MazeFourStage_{i*20}k')
    updates=[json.loads(x) for x in (R/f'round{i}/ppo-updates.jsonl').read_text().splitlines()];assert updates and any(x['actor_changed'] for x in updates)
    save(R/f'round{i}/completed.json',dict(accepted_environment_steps=i*20000,additional_steps=20000,optimizer_updates=len(updates),changed_updates=sum(x['actor_changed'] for x in updates),discarded_queued=audit['discarded_queued_transitions']))
    plan(i);print('Verified actual PPO steps',i*20000,'optimizer updates',len(updates))
def analyze(i):
    from AnalyzeIntegratedGrowth import metrics
    ds=[read(p) for p in (C/f'fourstage/r{i}').glob('*.json')];assert len(ds)==64;baseline=ds if i==0 else [read(p) for p in (C/'fourstage/r0').glob('*.json')];bm={d['slot']:d for d in baseline};rows=[]
    for s in range(1,9):
        sub=[d for d in ds if d['spawn']==s];old=[bm[d['slot']] for d in sub]
        rows.append(dict(spawn=s,before=metrics(old),after=metrics(sub),stages=[sum(d['highest_stage']>=j for d in sub) for j in range(1,5)]))
    for d in ds:
        assert all(max(map(abs,r['sigma']))==0 for r in d['rows']);assert d['stage_reward']<=.40001
    total=metrics(ds);viol=[]
    for r in rows:
        a,b=r['before'],r['after']
        if b['goals']<a['goals'] or b['falls']>a['falls'] or (b['seconds'] is not None and b['seconds']>a['seconds']*1.01):viol.append(r['spawn'])
    total.update(round=i,per_start=rows,protection_passed=not viol,violations=viol);save(R/f'evaluation-{i}.json',total);print(json.dumps({k:v for k,v in total.items() if k!='per_start'},indent=2))
    if i==3:
        prior=read(R/'evaluation-0.json');growth=total['protection_passed'] and total['goals']>=prior['goals'] and total['normalized_arrival']<prior['normalized_arrival']*.99
        save(R/'extension.json',dict(approved=growth,reason='Requires full success/fall/start-time preservation AND >=1% normalized time improvement',evaluated_round=3))
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:globals()[sys.argv[1]](int(sys.argv[2]))
