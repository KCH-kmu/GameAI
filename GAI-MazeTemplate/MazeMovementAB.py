"""Matched old/new movement loss experiment, no deployment, no PPO."""
import json,hashlib,statistics,sys
from pathlib import Path
import numpy as np
R=Path('Diagnostics/MovementLossAB');C=Path('Diagnostics/TeacherCollection');MODES=['before','after']
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evaljob(branch,i,model):
    name=f'{branch}-r{i}'
    entries=[dict(spawn=s%8+1,label=name,model=model,seed=101+s*100000,mode='fixed',case='',repeat=0,compact=True) for s in range(64)]
    return dict(run=f'movement-loss-ab/{name}',expected=64,entries=entries)
def prepare():
    import torch
    from MazeAppliedMovementLoss import applied_movement,movement_imitation_loss
    from MazeIntegratedPolicy import make_policy,export
    from MazeProtectedRecovery import mean_action
    R.mkdir(exist_ok=False);torch.set_num_threads(2)
    previous=read('Diagnostics/NoNoise/protocol.json');assert all(sha(p)==h for p,h in previous['hashes'].items())
    initial=previous['initial_weights'];a=np.load('Diagnostics/NoNoise/train.npz')
    hashes={p:sha(p) for p in [initial,'Diagnostics/NoNoise/train.npz','MazeAppliedMovementLoss.py','MazeMovementAB.py','MazeIntegratedPolicy.py','MazeLocalRecoveryModel.py','Assets/AIG-Works/MazeProject/Scripts/FP_0000000_Agent.cs','Assets/AIG-Works/MazeProject/Scripts/MazeMatchedRecovery.cs','Assets/Editor/MazeTeacherCollection.cs']};hashes.update(previous['hashes'])
    # Reuse the exact approved dataset, never read validation states as training data.
    save(R/'protocol.json',dict(hashes=hashes,initial=initial,dataset='Diagnostics/NoNoise/train.npz',rows=len(a['spawn']),rounds=3,samples_per_round=20000,branches=MODES,validation_in_training=False,final20_used=False,ppo_updates=0,noise=0,loss_before='MSE(raw mean /3, recorded component-clipped action)',loss_after='MSE(applied_movement(raw mean /3), applied_movement(recorded action))',learning_rate=.0001,architecture='same frozen prior plus same correction network',automatic_deployment=False,seed_note='Matched historical development seeds; not a fresh final holdout. Baseline rerun this experiment.'))
    for i in range(1,4):
        rng=np.random.default_rng(19007+i);chunks=[];left=20000
        while left:
            n=min(256,left);chunks.append(rng.choice(len(a['weight']),n,p=a['weight']));left-=n
        np.save(R/f'samples-r{i}.npy',np.concatenate(chunks))
    raw=torch.tensor([[0.,0.],[.2,.3],[2.,0.],[-2.,0.],[1.,1.],[2.,2.],[.8,.8],[.3,-.4]],requires_grad=True)
    expected=torch.tensor([[0.,0.],[.2,.3],[1.,0.],[-1.,0.],[2**-.5,2**-.5],[2**-.5,2**-.5],[2**-.5,2**-.5],[.3,-.4]])
    assert torch.allclose(applied_movement(raw),expected,atol=1e-7)
    equal=movement_imitation_loss(raw,expected);assert equal<1e-12;equal.backward();assert torch.isfinite(raw.grad).all()
    direction=movement_imitation_loss(torch.tensor([[.5,0.]]),torch.tensor([[0.,.5]]));speed=movement_imitation_loss(torch.tensor([[.5,0.]]),torch.tensor([[.2,0.]]));assert direction>0 and speed>0
    interior=torch.tensor([[.2,.3]],dtype=torch.float64,requires_grad=True);assert torch.autograd.gradcheck(applied_movement,(interior,))
    p=make_policy(torch.load(initial,weights_only=False));q=make_policy(torch.load(initial,weights_only=False));ix=np.arange(len(a['spawn']))[::8];obs=[torch.tensor(a[k][ix]) for k in ['rays','vec']]
    with torch.no_grad():
        pred=mean_action(p.actor,obs);other=mean_action(q.actor,obs);assert torch.equal(pred,other)
        target=torch.tensor(a['actions'][ix]);errors=[]
        for s in range(1,9):
            mask=a['spawn'][ix]==s;errors.append(dict(spawn=s,before_mse=float((pred[mask]-target[mask]).square().mean()),after_mse=float(movement_imitation_loss(pred[mask],target[mask]))))
    maxerr=0.;rows=0
    for entry in previous['manifest']:
        assert sha(entry['path'])==entry['sha256'];d=read(entry['path']);assert d['mode']=='fixed' and d['outcome']=='Goal' and not d['source_case']
        raw=np.asarray([x['mean'] for x in d['rows']],dtype=np.float32);actual=np.asarray([x['applied_movement'] for x in d['rows']]);calc=applied_movement(torch.tensor(raw)).numpy();maxerr=max(maxerr,float(np.max(np.abs(calc-actual))));rows+=len(raw)
    assert maxerr<2e-6
    random=np.random.default_rng(55107).uniform(-4,4,(100,2)).astype(np.float32);cases=np.concatenate([raw[:8],random]);save(R/'unity-transform-cases.json',dict(raw=cases.tolist(),expected=applied_movement(torch.tensor(cases)).tolist()))
    save(R/'preflight.json',dict(equivalent_movement_loss=float(equal.detach()),finite_gradients=True,interior_gradient_check=True,wrong_direction_loss=float(direction),wrong_speed_loss=float(speed),initial_branch_output_identical=True,recorded_rows_checked=rows,max_recorded_movement_error=maxerr,initial_per_start_errors=errors))
    export(p.actor.state_dict(),'Assets/AIG-Works/MazeProject/Models/MazeMovementAB_baseline')
    save(C/'movement-loss-ab-baseline.json',[evaljob('baseline',0,'Assets/AIG-Works/MazeProject/Models/MazeMovementAB_baseline.onnx')]);print('Prepared matched A/B, preflight passed',maxerr)
def train(i):
    import torch
    from MazeAppliedMovementLoss import movement_imitation_loss
    from MazeIntegratedPolicy import make_policy,export
    from MazeProtectedRecovery import mean_action
    torch.set_num_threads(2);protocol=read(R/'protocol.json');assert 1<=i<=3
    assert read(R/'unity-transform-check.json')['pass']
    for path,h in protocol['hashes'].items():assert sha(path)==h,path
    a=np.load(protocol['dataset']);indices=np.load(R/f'samples-r{i}.npy');assert len(indices)==20000;initial=torch.load(protocol['initial'],weights_only=False);jobs=[]
    for branch in MODES:
        folder=R/branch;folder.mkdir(exist_ok=True);assert not (folder/f'round{i}.pt').exists();torch.manual_seed(9217)
        p=make_policy(initial);params=[v for v in p.actor.parameters() if v.requires_grad];opt=torch.optim.Adam(params,lr=1e-4)
        if i>1:
            prev=torch.load(folder/f'round{i-1}.pt',weights_only=False);assert prev['samples']==(i-1)*20000;p.actor.load_state_dict(prev['Policy']);opt.load_state_dict(prev['optimizer'])
        start={k:v.clone() for k,v in p.actor.state_dict().items()};losses=[];changed=0;used=0
        for j in range(0,20000,256):
            ix=indices[j:j+256];obs=[torch.tensor(a[k][ix]) for k in ['rays','vec']];target=torch.tensor(a['actions'][ix]);pred=mean_action(p.actor,obs)
            loss=(pred-target).square().mean() if branch=='before' else movement_imitation_loss(pred,target)
            prev=[v.detach().clone() for v in params];opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();changed+=int(any(not torch.equal(x,y) for x,y in zip(prev,params)));losses.append(float(loss.detach()));used+=len(ix)
        state=p.actor.state_dict();changes=[k for k in initial if not torch.equal(initial[k],state[k])];assert changes and all('.correction.' in k for k in changes)
        torch.save(dict(Policy=state,optimizer=opt.state_dict(),samples=i*20000),folder/f'round{i}.pt');name=f'MazeMovementAB_{branch}_r{i}';export(state,'Assets/AIG-Works/MazeProject/Models/'+name)
        save(folder/f'round{i}-training.json',dict(added_samples=used,total_samples=i*20000,updates=len(losses),changed_updates=changed,sample_indices_sha256=sha(R/f'samples-r{i}.npy'),only_correction_changed=True,noise_distribution_parameters_unchanged=True,mean_loss=statistics.mean(losses),environment_training_steps=0,ppo_updates=0))
        jobs.append(evaljob(branch,i,'Assets/AIG-Works/MazeProject/Models/'+name+'.onnx'));print('trained',branch,i,used,changed,flush=True)
    save(C/f'movement-loss-ab-r{i}.json',jobs)
def read_runs(branch,i):
    files=list((C/f'movement-loss-ab/{branch}-r{i}').glob('*.json'));assert len(files)==64;return [read(p) for p in files]
def analyze(i):
    from AnalyzeIntegratedGrowth import metrics
    base=read_runs('baseline',0);bm={d['slot']:d for d in base};reports=[]
    for branch in MODES:
        ds=read_runs(branch,i);rows=[];violations=[]
        for d in ds:
            b=bm[d['slot']];assert d['seed']==b['seed'] and d['spawn']==b['spawn'] and d['rows'][0]['observations']==b['rows'][0]['observations'];assert not d['teacher'] and not d['source_case'];assert all(max(abs(z) for z in x['sigma'])==0 for x in d['rows'])
        for s in range(1,9):
            sub=[d for d in ds if d['spawn']==s];a,b=metrics([d for d in base if d['spawn']==s]),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and bm[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(bm[d['slot']]['seconds'] for d in common) if common else None
            newfails=sum(d['outcome']!='Goal' and bm[d['slot']]['outcome']=='Goal' for d in sub);newfalls=sum(d['outcome']=='Fall' and bm[d['slot']]['outcome']!='Fall' for d in sub)
            if b['goals']<a['goals'] or b['falls']>a['falls'] or newfails or newfalls:violations.append(dict(spawn=s,goals_before=a['goals'],goals_after=b['goals'],new_paired_failures=newfails,new_paired_falls=newfalls))
            rows.append(dict(spawn=s,before=a,after=b,common_successes=len(common),paired_time_ratio=ratio,new_paired_failures=newfails))
        six=rows[5];speed=six['paired_time_ratio'] is not None and six['paired_time_ratio']<=1.01
        if six['before']['goals']==six['after']['goals'] and six['before']['seconds'] and (six['after']['seconds'] or 1e9)>six['before']['seconds']*1.01:speed=False
        total=metrics(ds);baseline=metrics(base);ratios=[x['paired_time_ratio'] for x in rows if x['paired_time_ratio'] is not None];growth=total['goals']>=baseline['goals']+4 or bool(ratios) and statistics.mean(ratios)<=.95
        r=dict(branch=branch,round=i,samples=i*20000,baseline=baseline,totals=total,per_start=rows,violations=violations,preserved=not violations,six_speed_preserved=speed,growth=growth,eligible=not violations and speed and growth,paired_initial_state_verified=True,zero_noise_verified=True,deployed=False);save(R/branch/f'round{i}-evaluation.json',r);reports.append(r)
    assert read(R/'before'/f'round{i}-training.json')['sample_indices_sha256']==read(R/'after'/f'round{i}-training.json')['sample_indices_sha256']
    if i==3:save(R/'extension-gate.json',dict(extend=reports[1]['eligible'],candidate='after',preserved=reports[1]['preserved'],six_speed_preserved=reports[1]['six_speed_preserved'],growth=reports[1]['growth'],additional_training_started=False,reason='Preserve per-start goals/falls and all paired successful cases; S6 common-success time <=1% slower; then assess growth.'))
    print(json.dumps([{k:r[k] for k in ['branch','round','totals','preserved','six_speed_preserved','growth']} for r in reports],indent=2))
def final():
    protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items());reports={b:[read(R/b/f'round{i}-evaluation.json') for i in range(1,4)] for b in MODES};base=reports['before'][0]['baseline']
    lines=['실제 이동 기준 손실 A/B 비교','기존 모델 보존. 동일 초기 가중치/정상 시연/배치 순서/학습률/업데이트수. 손실만 변경. PPO0, 모든 행동잡음0.',
      '수정전: raw mean/3와 기록된 action의 MSE. 수정후: 양쪽 모두 축[-1,1] 제한 + 벡터 길이<=1 후 MSE. 실제 XZ속도/moveSpeed를 비교하며 충돌 후 위치를 예측하는 손실은 아님.',
      '각분기 2만표본씩3회=6만 표본, 총12만 시연 표본, 환경학습스텝0. 회차당79번 업데이트. 검증/최종20상태 학습 제외.',
      '동일 개발검증 seed를 반복 사용. 각시작점8회는 독립 경로8개가 아니며 고정행동 물리/배치 반복평가. 새 최종검증 성적은 아님.',
      '보정도착시간=성공 초/시작점별 경로길이 기반 기준초. 실패 제외 평균이므로 성공률 및 공동성공 시간비와 함께 해석.',
      '', '시점 | 성공/64 | 추락 | 평균보정시간', f'기존 재평가 | {base["goals"]} | {base["falls"]} | {base["normalized_arrival"]:.3f}']
    for i in range(3):
      for b in MODES:
        r=reports[b][i];t=r['totals'];lines.append(f'{b} {r["samples"]} | {t["goals"]} | {t["falls"]} | {t["normalized_arrival"]}')
    fmt=lambda v:'-' if v is None else f'{v:.3f}'
    for i in range(3):
        lines+=['',f'{(i+1)*20000}표본 시작점별 비교','시작점 | 기존/전/후 성공(/8) | 기존/전/후 추락 | 기존/전/후 보정시간 | 전/후 공동성공 시간비']
        for x,y in zip(reports['before'][i]['per_start'],reports['after'][i]['per_start']):
            a,b,c=x['before'],x['after'],y['after'];lines.append(f'{x["spawn"]} | {a["goals"]}/{b["goals"]}/{c["goals"]} | {a["falls"]}/{b["falls"]}/{c["falls"]} | {fmt(a["normalized_arrival"])}/{fmt(b["normalized_arrival"])}/{fmt(c["normalized_arrival"])} | {fmt(x["paired_time_ratio"])}/{fmt(y["paired_time_ratio"])}')
    gate=read(R/'extension-gate.json');lines+=['','추가학습 판단: '+json.dumps(gate,ensure_ascii=False),'기존 모델을 교체하지 않음. 원본 모델/자료 해시 유지.']
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');save(R/'summary.json',dict(total_sampled_pairs=120000,environment_training_steps=0,deployed=False,extension=gate,final={b:reports[b][-1] for b in MODES}));print('Saved report')
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':prepare()
    elif cmd=='train':train(int(sys.argv[2]))
    elif cmd=='analyze':analyze(int(sys.argv[2]))
    elif cmd=='final':final()
