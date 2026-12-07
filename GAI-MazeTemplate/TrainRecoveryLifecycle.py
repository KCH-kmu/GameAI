"""Conditional recovery with runtime hysteresis; sequential20k..100k experiment.
Old policy and physical observations are frozen. Extra scalar is internal recovery gain.
"""
import sys,json,shutil,statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
from TrainHumanRecoveryFull import build as full_policy
from MazeScopedReplayData import read,save,sha,entries,job,C
from MazeScopedCorrection import export_policy
from MazeAppliedMovementLoss import applied_movement
from AnalyzeIntegratedGrowth import metrics
torch.set_num_threads(2)
R=Path('Diagnostics/RecoveryLifecycle');PRE=Path('Diagnostics/HumanRecoveryFull')

class ModeBody(nn.Module):
    def __init__(self,base):super().__init__();self.base=base
    @property
    def memory_size(self):return self.base.memory_size
    def forward(self,inputs,memories=None,sequence_length=1):
        x,m=self.base([inputs[0],inputs[1][:,:242]],memories=memories,sequence_length=sequence_length)
        return torch.cat([x,inputs[1][:,242:243]],dim=1),m

class ModeMean(nn.Module):
    def __init__(self,full):super().__init__();self.full=full;self.in_features=full.in_features+1;self.out_features=2
    def forward(self,x):
        state=x[:,:-1];gain=x[:,-1:].clamp(0,1)
        return self.full.accepted(state)+3*gain*self.full.gate(state)*self.full.recovery_head(torch.tanh(state))

def build():
    p=full_policy();p.actor.load_state_dict(torch.load(PRE/'r1/checkpoint.pt',weights_only=False)['Policy'])
    p.actor.network_body=ModeBody(p.actor.network_body);d=p.actor.action_model._continuous_distribution;d.mu=ModeMean(d.mu)
    specs=list(p.behavior_spec.observation_specs);specs[1]=specs[1]._replace(shape=(243,));p.behavior_spec=p.behavior_spec._replace(observation_specs=specs)
    for n,v in p.actor.named_parameters():v.requires_grad_('.recovery_head.' in n)
    return p

def plans(i):
    model=f'Assets/AIG-Works/MazeProject/Models/MazeLifecycle_{i*20}k.onnx';normal=entries(model,f'{i*20}k',180000001,True);rec=[dict(skip=True) for _ in range(64)]
    for e in normal:e['recovery_lifecycle']=True
    for c in read('Diagnostics/ScopedReplay/cases.json'):
        if c['split']=='validation':rec[c['slot']]=dict(spawn=c['spawn'],seed=c['seed'],model=model,label=f'{i*20}k',mode='fixed',case=c['path'],repeat=0,compact=True,recovery_lifecycle=True)
    job(f'lifecycle-eval-{i}.json',[dict(run=f'lifecycle/r{i}-normal',expected=64,entries=normal),dict(run=f'lifecycle/r{i}-recovery',expected=16,entries=rec)])

def prepare():
    R.mkdir(exist_ok=False);(R/'preserved').mkdir();paths=['Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx','Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity',str(PRE/'r1/checkpoint.pt'),str(PRE/'train.npz')]
    for path in paths:shutil.copy2(path,R/'preserved'/Path(path).name)
    save(R/'protocol.json',dict(hashes={p:sha(p) for p in paths},prior_samples=20000,new_samples=80000,total_samples=100000,rounds=[20000,40000,60000,80000,100000],sequential_experimental_lineage=True,deployment='Never replace accepted original unless all protection gates pass',conditioning='Existing250ray+242vector untouched; append1 internal recovery gain',runtime_route=False,spawn_hint=False,learning_only_active_mode=True,final20_used=False,validation_fit=False,normal_cases=64,recovery_cases=16,noise=0,timeout=120,controller=dict(stall_wall_seconds=.6,stall_free_seconds=.8,release_distance=1.2,release_speed=1.2,release_progress_seconds=.3,fade_seconds=.3,cooldown_seconds=.5,max_active_seconds=4)))
    p=build();torch.save(dict(Policy=p.actor.state_dict(),optimizer=torch.load(PRE/'r1/checkpoint.pt',weights_only=False)['optimizer'],samples=20000),R/'initial20k.pt')
    a=np.load(PRE/'train.npz');x=torch.tensor(a['features']);mu=p.actor.action_model._continuous_distribution.mu
    with torch.no_grad():
        base=mu.full.accepted(x)/3;off=mu(torch.cat([x,torch.zeros((len(x),1))],1))/3;on=mu(torch.cat([x,torch.ones((len(x),1))],1))/3;old=mu.full(x)/3
    assert torch.equal(base,off) and torch.allclose(on,old,atol=1e-7)
    save(R/'offline.json',dict(mode_zero_exact_prior=True,mode_one_old20k_error=float((on-old).abs().max()),training_updates=0,internal_mode_only=True))
    export_policy(p,'Assets/AIG-Works/MazeProject/Models/MazeLifecycle_20k');plans(1);print('Prepared20k checkpoint with lifecycle; OFF exact prior, ON same learned residual')

def train(i):
    assert 2<=i<=5;assert (R/'r1/evaluation.json').exists()
    # User requested the full100k experimental curve. Rejected candidates stay isolated.
    parent=R/'initial20k.pt' if i==2 else R/f'r{i-1}/checkpoint.pt';ck=torch.load(parent,weights_only=False);assert ck['samples']==(i-1)*20000
    for p,h in read(R/'protocol.json')['hashes'].items():assert sha(p)==h
    p=build();p.actor.load_state_dict(ck['Policy']);initial={k:v.clone() for k,v in p.actor.state_dict().items()};head=p.actor.action_model._continuous_distribution.mu.full.recovery_head
    opt=torch.optim.Adam(head.parameters(),lr=.0003);opt.load_state_dict(ck['optimizer']);a=np.load(PRE/'train.npz');rng=np.random.default_rng(13300+i);used=updates=changed=0;losses=[];ids=[];folder=R/f'r{i}';folder.mkdir(exist_ok=False)
    while used<20000:
        ix=rng.choice(len(a['weight']),min(256,20000-used),p=a['weight']);ids.extend(ix.tolist());x=torch.tensor(a['features'][ix]);base=torch.tensor(a['base'][ix]);gate=torch.tensor(a['gate'][ix,None]);target=torch.tensor(a['action'][ix])
        # Recovery-only expert learns conditional action for mode1; mode0 is exact frozen prior.
        pred=base+gate*head(torch.tanh(x));loss=(applied_movement(pred)-applied_movement(target)).square().mean();before=[v.detach().clone() for v in head.parameters()]
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();changed+=int(any(not torch.equal(v,b) for v,b in zip(head.parameters(),before)));used+=len(ix);updates+=1;losses.append(float(loss.detach()))
        if used>=10000 and not (folder/'intermediate.pt').exists():torch.save(dict(Policy=p.actor.state_dict(),samples=(i-1)*20000+used),folder/'intermediate.pt')
    state=p.actor.state_dict();diff=[k for k in state if not torch.equal(state[k],initial[k])];assert diff and all('.recovery_head.' in k for k in diff)
    torch.save(dict(Policy=state,optimizer=opt.state_dict(),samples=i*20000),folder/'checkpoint.pt');np.save(folder/'sample-indices.npy',ids)
    save(folder/'training.json',dict(added_samples=used,cumulative_samples=i*20000,optimizer_updates=updates,changed_updates=changed,mean_loss=statistics.mean(losses),environment_steps=0,ppo_updates=0,prior_unchanged=True,experimental_continuation=True))
    export_policy(p,f'Assets/AIG-Works/MazeProject/Models/MazeLifecycle_{i*20}k');plans(i);print('Trained cumulative',i*20000,'added',used,'updates',updates,'loss',statistics.mean(losses))

def analyze(i):
    baseline={'normal':{d['slot']:d for d in [read(p) for p in (C/'scoped-replay/normal-validation').glob('*.json')]},'recovery':{d['slot']:d for d in [read(p) for p in (C/'scoped-replay/recovery-current').glob('*.json')]}};report=dict(round=i,cumulative_samples=i*20000,groups={},violations=[],deployed=False)
    for label,n in [('normal',64),('recovery',16)]:
        ds=[read(p) for p in (C/f'lifecycle/r{i}-{label}').glob('*.json')];assert len(ds)==n;bm=baseline[label];paired=[bm[d['slot']] for d in ds];rows=[]
        for d in ds:
            b=bm[d['slot']];assert d['seed']==b['seed'] and d['mode']=='fixed'
            if label=='normal':
                ao=d['rows'][0]['observations'];bo=b['rows'][0]['observations'];assert ao[0]==bo[0] and ao[1][:242]==bo[1] and len(ao[1])==243
            else:assert d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
            assert all(max(abs(v) for v in r['sigma'])==0 for r in d['rows'])
        for s in range(1,9):
            sub=[d for d in ds if d['spawn']==s];old=[bm[d['slot']] for d in sub];a,b=metrics(old),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and bm[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(bm[d['slot']]['seconds'] for d in common) if common else None
            lost=sum(bm[d['slot']]['outcome']=='Goal' and d['outcome']!='Goal' for d in sub);newfalls=sum(d['outcome']=='Fall' and bm[d['slot']]['outcome']!='Fall' for d in sub)
            if lost or newfalls or label=='normal' and (ratio is None or ratio>1.01):report['violations'].append(f'{label}/S{s}:lost={lost},newfalls={newfalls},time_ratio={ratio}')
            rows.append(dict(spawn=s,before=a,after=b,paired_time_ratio=ratio,lost_successes=lost,new_falls=newfalls,activation_count=sum(d['rows'][-1]['recovery_activations'] for d in sub),release_count=sum(d['rows'][-1]['recovery_releases'] for d in sub)))
        phases={};bad=0
        for d in ds:
            for r in d['rows']:
                phase=r['recovery_phase'];phases[phase]=phases.get(phase,0)+1;bad+=int(phase in ['Normal','Cooldown'] and r['recovery_gain']!=0)
        assert bad==0
        report['groups'][label]=dict(before=metrics(paired),after=metrics(ds),per_start=rows,phase_rows=phases,invalid_off_gain_rows=bad,activations=sum(r['activation_count'] for r in rows),releases=sum(r['release_count'] for r in rows))
    report['preservation_passed']=not report['violations'];report['new_goals']=report['groups']['recovery']['after']['goals']-report['groups']['recovery']['before']['goals'];report['growth']=report['preservation_passed'] and report['new_goals']>=2
    save(R/f'r{i}/evaluation.json',report);print(json.dumps(dict(round=i,cumulative_samples=i*20000,goals={k:v['after']['goals'] for k,v in report['groups'].items()},falls={k:v['after']['falls'] for k,v in report['groups'].items()},activations={k:v['activations'] for k,v in report['groups'].items()},preserved=report['preservation_passed'],violations=report['violations']),indent=2))

def final():
    reports=[read(R/f'r{i}/evaluation.json') for i in range(1,6)];ts=[read(R/f'r{i}/training.json') for i in range(2,6)];assert sum(t['added_samples'] for t in ts)==80000
    initial=torch.load(R/'initial20k.pt',weights_only=False)['Policy']
    for i in range(2,6):
        ck=torch.load(R/f'r{i}/checkpoint.pt',weights_only=False);assert ck['samples']==i*20000 and len(np.load(R/f'r{i}/sample-indices.npy'))==20000;assert all(torch.equal(v,ck['Policy'][k]) for k,v in initial.items() if '.recovery_head.' not in k)
    for p,h in read(R/'protocol.json')['hashes'].items():assert sha(p)==h
    save(R/'summary.json',dict(prior_samples=20000,added_samples=80000,total_samples=100000,added_optimizer_updates=sum(t['optimizer_updates'] for t in ts),environment_steps=0,prior_preserved=True,deployed=False,reports=reports))
    lines=['정체 감지·탈출 후 복귀 방식 누적10만 표본 실험','기존2만에서 이어서2만씩4회 추가, 실제 추가8만. 실험 후보는 연속 학습하되 원본 모델은 보존. 환경학습/PPO0. 검증 상태 학습 미사용.',
    '기존250ray+242vector는 유지하며 내부보정gain1개를 끝에 추가. 물리센서/골/시간제한/잡음 조건 유지. 코드가 방향/목표를 정하거나 이동을 막지 않는다.',
    '0.6~0.8초 정체에서 활성화,1.2m 탈출 및속도1.2 이상0.3초 유지 시0.3초에 걸쳐 해제,0.5초 재활성화 대기. 최대4초 보정 후 재판단. gain0은 원정책 출력과 정확히 동일. 이는 수동 설정된 전환 규칙이지 학습된 정체 판정기가 아니다.',
    '조건부 복구망은 활성상태(mode1) 시연으로 학습. 비활성/해제는 고정 규칙. 고정잡음0, 정상64회/기존복구16개 비교.','누적표본 | 정상성공/64 | 복구성공/16 | 추락 | 보호통과']
    for r in reports:lines.append(f'{r["cumulative_samples"]} | {r["groups"]["normal"]["after"]["goals"]} | {r["groups"]["recovery"]["after"]["goals"]} | {sum(g["after"]["falls"] for g in r["groups"].values())} | {r["preservation_passed"]}')
    for r in reports:
        lines+=['',str(r['cumulative_samples'])+'표본: 시작점 | 정상성공/8 | 정상보정도착시간 | 정상시간비 | 복구성공/2 | 복구추락 | 복구활성/해제']
        for n,c in zip(r['groups']['normal']['per_start'],r['groups']['recovery']['per_start']):lines.append(f'{n["spawn"]} | {n["after"]["goals"]} | {n["after"]["normalized_arrival"]} | {n["paired_time_ratio"]} | {c["after"]["goals"]} | {c["after"]["falls"]} | {c["activation_count"]}/{c["release_count"]}')
        lines.append('위반: '+json.dumps(r['violations'],ensure_ascii=False))
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');print('Completed exact cumulative100k audit; original unchanged')

if __name__=='__main__':
    if sys.argv[1] in ['train','analyze','plans']:globals()[sys.argv[1]](int(sys.argv[2]))
    else:globals()[sys.argv[1]]()
