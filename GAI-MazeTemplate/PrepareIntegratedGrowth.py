import json,hashlib,copy
from pathlib import Path
import numpy as np,torch,yaml
from MazeIntegratedPolicy import make_policy,BASE,FIT
from MazeLocalRecoveryModel import build_rest,export_policy
from MazeProtectedRecovery import mean_action
ROOT=Path('Diagnostics/IntegratedGrowth')
def prepare():
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'plan.json').exists():raise RuntimeError('Already prepared')
    latest=json.loads(Path('Diagnostics/TeacherCollection/latest-preparation.json').read_text());assert latest['ready']
    dataset=latest['package'];assert hashlib.sha256(Path(dataset).read_bytes()).hexdigest()==latest['package_sha256']
    data=np.load(dataset);torch.set_num_threads(2);torch.manual_seed(9217)
    p=make_policy();baseline=build_rest(torch.load(BASE,weights_only=False)['Policy'],torch.load(FIT,weights_only=False))
    ix=np.linspace(0,len(data['take'])-1,1024,dtype=int);obs=[torch.tensor(data[k][ix]) for k in ['rays','vec']]
    with torch.no_grad():err=float((mean_action(p.actor,obs)-mean_action(baseline.actor,obs)).abs().max())
    assert err==0
    torch.save(p.actor.state_dict(),ROOT/'initial-policy.pt');export_policy(p,'Assets/AIG-Works/MazeProject/Models/MazeIntegrated_r0')
    cfg=yaml.safe_load(Path('config/MazeHumanGrowth1.yaml').read_text());b=cfg['behaviors']['MazePurePolicy'];b['hyperparameters'].update(buffer_size=1024,batch_size=256,learning_rate=5e-5,beta=0.0,epsilon=.1)
    b['time_horizon']=64;b['keep_checkpoints']=20;b['behavioral_cloning'].update(demo_path=dataset,strength=3.,samples_per_update=2048);b['summary_freq']=2000
    for i in range(1,6):
        b['max_steps']=20000*i;Path(f'config/MazeIntegrated{i}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    paths=[BASE,FIT,dataset,'MazeIntegratedPolicy.py','MazeIntegratedDemonstrations.py','TrainMazeIntegrated.py','MazeExactBudget.py']+[f'config/MazeIntegrated{i}.yaml' for i in range(1,6)]
    plan=dict(initial_policy='current MazeHuman80kRecovered (late), exactly reproduced before training',initial_train_observation_max_error=err,dataset=dataset,dataset_sha256=latest['package_sha256'],training_rows=len(data['take']),trainable_parameters=sum(x.numel() for x in p.actor.parameters() if x.requires_grad),frozen_prior=True,initial_weights=str(ROOT/'initial-policy.pt'),steps_per_round=20000,first_rounds=3,optional_rounds_after_growth_review=2,automatic_deployment=False,parallel_training_agents=16,why16='20000/16 decisions spans approximately125 simulation seconds per agent, exposing120s timeout; evaluation still64 parallel',evaluation_modes={'fixed':[0,0],'low':[.00299998559,.00299998443],'high':[.127817571,.130441323],'native':[.336045742,.334872007]},time_reward='TRAIN only -0.005/s * median_reference/start_reference; same 120s timeout; validation geometry/action/noise unchanged',hashes={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in paths},validation_in_training=False,holdout_final20_in_training=False)
    (ROOT/'plan.json').write_text(json.dumps(plan,indent=2));print({k:v for k,v in plan.items() if k!='hashes'})
def evalplan(i):
    root=Path('Diagnostics/TeacherCollection');name=f'integrated-eval-{i}.json';assert not (root/name).exists()
    jobs=[]
    for mode in ['fixed','low','high','native']:
        entries=[dict(spawn=slot%8+1,label=f'r{i}',model=f'Assets/AIG-Works/MazeProject/Models/MazeIntegrated_r{i}.onnx',seed=101+slot*100000,mode=mode,case='',repeat=0,compact=True) for slot in range(64)]
        jobs.append(dict(run=f'integrated-evaluation/r{i}-{mode}',expected=64,entries=entries))
    (root/name).write_text(json.dumps(jobs,indent=2));print(name)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:evalplan(int(sys.argv[1]))
    else:prepare()
