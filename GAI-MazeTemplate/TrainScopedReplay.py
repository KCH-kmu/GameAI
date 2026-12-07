"""Frozen support/base, guarded supervised residual updates. Never modifies preview."""
import sys,json,statistics
from pathlib import Path
import numpy as np,torch
from MazeScopedReplayData import R,C,M,read,save,sha,entries,job
from MazeScopedCorrection import policy,export_policy
from MazeAppliedMovementLoss import applied_movement
torch.set_num_threads(2)
def train(i):
    assert 1<=i<=3 and read(R/'pretrain-gate.json')['allow_training']
    for path,h in read(R/'protocol.json')['hashes'].items():assert sha(path)==h,path
    audit=read(R/'data-audit.json');assert sha(R/'train.npz')==audit['training_npz_sha256']
    folder=R/f'round{i}';folder.mkdir(exist_ok=False);data=torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False);p=policy(data,.05);mu=p.actor.action_model._continuous_distribution.mu
    initial={k:v.clone() for k,v in p.actor.state_dict().items()}
    for v in mu.correction.parameters():v.requires_grad_(True)
    opt=torch.optim.Adam(mu.correction.parameters(),lr=1e-5)
    if i>1:
        ck=torch.load(R/f'round{i-1}'/'checkpoint.pt',weights_only=False);assert ck['sampled_pairs']==(i-1)*20000;p.actor.load_state_dict(ck['Policy']);opt.load_state_dict(ck['optimizer'])
    a=np.load(R/'train.npz');rng=np.random.default_rng(23301+i);used=0;updates=0;changed=0;losses=[];normal_loss=[];repair_loss=[];selected=[]
    while used<20000:
        n=min(256,20000-used);ix=rng.choice(len(a['weight']),n,p=a['weight']);selected.extend(ix.tolist());x=torch.tensor(a['features'][ix]);gate=torch.tensor(a['gate'][ix]);base=torch.tensor(a['base'][ix]);target=torch.tensor(a['action'][ix]);normal=torch.tensor(a['kind'][ix]==0)
        pred=base+gate*.3*torch.tanh(mu.correction(torch.tanh(x)));error=(applied_movement(pred)-applied_movement(target)).square().mean(1)
        # Same records count once; extra normal weight protects successful motion.
        weights=torch.where(normal,20.,1.);loss=(error*weights).mean();before=[v.detach().clone() for v in mu.correction.parameters()]
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(mu.correction.parameters(),.1);opt.step();changed+=int(any(not torch.equal(x,y) for x,y in zip(before,mu.correction.parameters())))
        used+=n;updates+=1;losses.append(float(loss.detach()));normal_loss.extend(error[normal].detach().tolist());repair_loss.extend(error[~normal].detach().tolist())
        if used>=10000 and not (folder/'intermediate.pt').exists():torch.save(dict(Policy=p.actor.state_dict(),sampled_pairs=(i-1)*20000+used),folder/'intermediate.pt')
    state=p.actor.state_dict();different=[k for k in state if not torch.equal(state[k],initial[k])];assert different and all('.correction.' in k for k in different)
    torch.save(dict(Policy=state,optimizer=opt.state_dict(),sampled_pairs=i*20000),folder/'checkpoint.pt');np.save(folder/'sample-indices.npy',np.array(selected));name=f'Assets/AIG-Works/MazeProject/Models/MazeScopedReplay_r{i}';export_policy(p,name)
    save(folder/'training.json',dict(added_sampled_pairs=used,total_sampled_pairs=i*20000,optimizer_updates=updates,changed_updates=changed,lr=1e-5,normal_weight=20,mean_normal_mse=statistics.mean(normal_loss),mean_recovery_mse=statistics.mean(repair_loss) if repair_loss else None,normal_samples=len(normal_loss),recovery_samples=len(repair_loss),gate_and_base_unchanged=True,ppo_updates=0,environment_training_steps=0))
    full=entries(name+'.onnx',f'r{i}',180000001,True);recover=[dict(skip=True) for _ in range(64)]
    for c in read(R/'cases.json'):
        if c['split']=='validation':recover[c['slot']]=dict(spawn=c['spawn'],label=f'r{i}',model=name+'.onnx',seed=c['seed'],mode='fixed',case=c['path'],repeat=0,compact=True)
    job(f'scoped-replay-eval-{i}.json',[dict(run=f'scoped-replay/eval-r{i}-normal',expected=64,entries=full),dict(run=f'scoped-replay/eval-r{i}-recovery',expected=16,entries=recover)])
    print('trained',i,used,updates,changed)
def analyze(i):
    from AnalyzeIntegratedGrowth import metrics
    base=[read(p) for p in (C/'scoped-replay/normal-validation').glob('*.json')];bm={d['slot']:d for d in base};files=list((C/f'scoped-replay/eval-r{i}-normal').glob('*.json'));assert len(files)==64;ds=[read(p) for p in files];rows=[];violations=[]
    for d in ds:
        b=bm[d['slot']];assert d['seed']==b['seed'] and d['rows'][0]['observations']==b['rows'][0]['observations'];assert all(max(abs(v) for v in r['sigma'])==0 for r in d['rows'])
    for s in range(1,9):
        sub=[d for d in ds if d['spawn']==s];a,b=metrics([d for d in base if d['spawn']==s]),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and bm[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(bm[d['slot']]['seconds'] for d in common) if common else None
        ok=b['goals']==a['goals'] and b['falls']<=a['falls'] and len(common)==a['goals'];speed=ratio is not None and ratio<=1.01
        if not ok or s==6 and not speed:violations.append(s)
        rows.append(dict(spawn=s,before=a,after=b,common_successes=len(common),time_ratio=ratio,success_preserved=ok,time_preserved=speed))
    baseline_cases={read(p)['case_id']:read(p) for p in (C/'scoped-replay/recovery-current').glob('*.json')};recover=[]
    recfiles=list((C/f'scoped-replay/eval-r{i}-recovery').glob('*.json'));assert len(recfiles)==16
    for path in recfiles:
        d=read(path);b=baseline_cases[d['case_id']];matched=d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
        recover.append(dict(case=d['case_id'],spawn=d['spawn'],matched=matched,before=b['outcome'],after=d['outcome'],before_escape=b['escape_seconds'],after_escape=d['escape_seconds'],before_seconds=b['seconds']-b['branch_seconds'],after_seconds=d['seconds']-d['branch_seconds']))
    assert all(x['matched'] for x in recover),'Validation case reconstruction mismatch'
    report=dict(round=i,sampled_pairs=i*20000,normal=metrics(ds),per_start=rows,violations=violations,preservation_passed=not violations,six_speed_preserved=rows[5]['time_preserved'],recovery_validation=recover,recovery_goals_before=sum(x['before']=='Goal' for x in recover),recovery_goals_after=sum(x['after']=='Goal' for x in recover),recovery_falls_before=sum(x['before']=='Fall' for x in recover),recovery_falls_after=sum(x['after']=='Fall' for x in recover),deployed=False)
    save(R/f'round{i}'/'evaluation.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['per_start','recovery_validation']},indent=2))
def final():
    reports=[read(R/f'round{i}'/'evaluation.json') for i in range(1,4)];audit=read(R/'data-audit.json');protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items())
    lines=['Scoped 후보 데모 보강 및 학습 결과','현재 후보/보정범위/미리보기 모델과 씬 별도 보관 및 원본 해시 유지. 자동 모델교체 없음.',
      '정상 학습64회, 정상 검증64회. 복구상태48학습/16검증 사전분리. 짧은 deterministic 우회 prefix를 수집에만 사용; prefix행은 학습 미사용. 행동잡음0, 최종20상태 미사용.',
      f'선택된 성공 복구 에피소드 {audit["recovery_episodes"]}, 최종 정상행 {audit["normal_rows"]}, 복구행 {audit["recovery_rows"]}. 고정 gate가 비활성인 복구행 {audit["zero_gate_recovery_rows_excluded"]}개는 업데이트 불가능해 제외.',
      '기존 base/gate 고정, correction만 lr1e-5로 학습. 실제이동 손실 유지, 정상20배 손실. 기본 샘플 비중 정상90%/복구10%, 시작점/에피소드 균형. 회차당2만 표본,79업데이트,3회총6만 표본. PPO0.',
      '보정시간=성공초/시작점별 기준초. 실패 제외이므로 성공률과 공동성공 시간비 함께 해석. 같은 개발검증 재사용, 새 최종검증 주장 아님.',
      '회차 | 정상성공/64 | 추락 | 복구검증성공/16 | 복구추락 | 보호통과']
    for r in reports:lines.append(f'{r["round"]} | {r["normal"]["goals"]} | {r["normal"]["falls"]} | {r["recovery_goals_after"]} | {r["recovery_falls_after"]} | {r["preservation_passed"]}')
    fmt=lambda v:'-' if v is None else f'{v:.3f}'
    for r in reports:
        lines+=['',f'{r["sampled_pairs"]}표본','시작점 | 성공 전후/8 | 추락 전후 | 보정시간 전후 | 공동성공 시간비']
        for x in r['per_start']:
            a,b=x['before'],x['after'];lines.append(f'{x["spawn"]} | {a["goals"]}->{b["goals"]} | {a["falls"]}->{b["falls"]} | {fmt(a["normalized_arrival"])}->{fmt(b["normalized_arrival"])} | {fmt(x["time_ratio"])}')
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');save(R/'summary.json',dict(rounds=3,sampled_pairs=60000,ppo_updates=0,original_preserved=True,deployed=False,reports=reports));print('Saved report')
if __name__=='__main__':
    if sys.argv[1]=='train':train(int(sys.argv[2]))
    elif sys.argv[1]=='analyze':analyze(int(sys.argv[2]))
    elif sys.argv[1]=='final':final()
