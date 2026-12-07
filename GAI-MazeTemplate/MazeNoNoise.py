"""Deterministic demonstration-only ablation; never deploys automatically."""
import json,hashlib,statistics,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path('Diagnostics/NoNoise');C=Path('Diagnostics/TeacherCollection')
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    R.mkdir(exist_ok=False);data=defaultdict(list);manifest=[];seen=set();duplicates=0
    paths=sorted((C/'imitation-only/train-fixed').glob('*.json'));assert len(paths)==64
    for p in paths:
        d=read(p);assert d['mode']=='fixed' and d['outcome']=='Goal' and not d['teacher'] and not d['source_case']
        take=len(manifest);manifest.append(dict(path=str(p),sha256=sha(p),spawn=d['spawn'],seed=d['seed'],take=take))
        for row in d['rows'][2:]:
            assert [len(x) for x in row['observations']]==[250,242] and np.max(np.abs(row['sigma']))==0
            assert np.max(np.abs(np.clip(row['mean'],-1,1)-np.array(row['action'])))<2e-6
            obs=np.r_[row['observations'][0],row['observations'][1]];action=np.array(row['action'])
            key=hashlib.blake2b(np.r_[np.round(obs,5),np.round(action,4)].tobytes(),digest_size=16).digest()
            if key in seen:duplicates+=1;continue
            seen.add(key)
            for k,v in [('rays',row['observations'][0]),('vec',row['observations'][1]),('actions',action),('spawn',d['spawn']),('take',take)]:data[k].append(v)
    a={k:np.asarray(v,dtype=np.int32 if k in ['spawn','take'] else np.float32) for k,v in data.items()};w=np.zeros(len(a['take']))
    for s in range(1,9):
        takes=np.unique(a['take'][a['spawn']==s]);assert len(takes)
        for t in takes:
            ix=np.flatnonzero((a['spawn']==s)&(a['take']==t));w[ix]=1/8/len(takes)/len(ix)
    a['weight']=w;assert np.isclose(w.sum(),1);np.savez_compressed(R/'train.npz',**a)
    hashes=read('Diagnostics/ImitationOnly/protocol.json')['hashes'];hashes.update({str(R/'train.npz'):sha(R/'train.npz'),'MazeNoNoise.py':sha('MazeNoNoise.py'),'MazeIntegratedPolicy.py':sha('MazeIntegratedPolicy.py')})
    save(R/'protocol.json',dict(hashes=hashes,manifest=manifest,rows=len(w),duplicates_removed=duplicates,noise_sigma=0,ppo=False,stochastic_demonstrations_included=False,validation_included=False,final20_used=False,initial_weights='Diagnostics/IntegratedGrowth/initial-policy.pt',samples_per_round=20000,first_rounds=3,optional_rounds=2,unit='demonstration pairs sampled, not environment training steps',architecture='same identity-initialized joint-action residual; frozen baseline',automatic_deployment=False))
    print('Prepared',len(w),'no-noise rows from',len(manifest),'successes')
def train(i):
    import torch
    from MazeIntegratedPolicy import make_policy,export
    from MazeProtectedRecovery import mean_action
    torch.set_num_threads(2);torch.manual_seed(9217);protocol=read(R/'protocol.json')
    for p,h in protocol['hashes'].items():assert sha(p)==h,p
    assert not (R/f'round{i}.pt').exists()
    if i>=4:assert read(R/'extension-gate.json')['extend']
    initial=torch.load(protocol['initial_weights'],weights_only=False);p=make_policy(initial);params=[x for x in p.actor.parameters() if x.requires_grad];opt=torch.optim.Adam(params,lr=1e-4)
    if i>1:
        prev=torch.load(R/f'round{i-1}.pt',weights_only=False);assert prev['samples']==(i-1)*20000;p.actor.load_state_dict(prev['Policy']);opt.load_state_dict(prev['optimizer'])
    a=np.load(R/'train.npz');rng=np.random.default_rng(19007+i);used=0;changed=0;losses=[]
    while used<20000:
        n=min(256,20000-used);ix=rng.choice(len(a['weight']),n,p=a['weight']);obs=[torch.tensor(a[k][ix]) for k in ['rays','vec']];target=torch.tensor(a['actions'][ix])
        pred=mean_action(p.actor,obs);loss=(pred-target).square().mean();before=[x.detach().clone() for x in params];opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
        changed+=int(any(not torch.equal(x,y) for x,y in zip(before,params)));used+=n;losses.append(float(loss.detach()))
    state=p.actor.state_dict();changes=[k for k in initial if not torch.equal(initial[k],state[k])];assert changes and all('.correction.' in k for k in changes)
    torch.save(dict(Policy=state,optimizer=opt.state_dict(),samples=i*20000),R/f'round{i}.pt');export(state,f'Assets/AIG-Works/MazeProject/Models/MazeNoNoise_r{i}')
    save(R/f'round{i}-training.json',dict(added_samples=used,total_samples=i*20000,updates=len(losses),changed_updates=changed,ppo_updates=0,environment_training_steps=0,action_noise=0,mean_loss=statistics.mean(losses),only_correction_changed=True))
    entries=[dict(spawn=s%8+1,label=f'no-noise{i}',model=f'Assets/AIG-Works/MazeProject/Models/MazeNoNoise_r{i}.onnx',seed=101+s*100000,mode='fixed',case='',repeat=0,compact=True) for s in range(64)]
    save(C/f'no-noise-eval-{i}.json',[dict(run=f'no-noise/eval-r{i}',expected=64,entries=entries)]);print('trained',i,used,changed)
def analyze(i):
    from AnalyzeIntegratedGrowth import metrics
    paths=list((C/f'no-noise/eval-r{i}').glob('*.json'));assert len(paths)==64;ds=[read(p) for p in paths];bs=[read(p) for p in (C/'integrated-evaluation/r0-fixed').glob('*.json')];bm={d['slot']:d for d in bs};rows=[];violations=[]
    for d in ds:
        b=bm[d['slot']];assert d['spawn']==b['spawn'] and d['seed']==b['seed'] and d['rows'][0]['observations']==b['rows'][0]['observations'];assert all(max(abs(v) for v in x['sigma'])==0 for x in d['rows'])
    for s in range(1,9):
        sub=[d for d in ds if d['spawn']==s];a,b=metrics([d for d in bs if d['spawn']==s]),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and bm[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(bm[d['slot']]['seconds'] for d in common) if common else None
        if b['goals']<a['goals'] or b['falls']>a['falls']:violations.append(s)
        rows.append(dict(spawn=s,before=a,after=b,common_successes=len(common),paired_time_ratio=ratio))
    s6=rows[5];speed=s6['paired_time_ratio'] is not None and s6['paired_time_ratio']<=1.01
    if s6['after']['goals']==s6['before']['goals'] and s6['after']['seconds']>s6['before']['seconds']*1.01:speed=False
    total=metrics(ds);base=metrics(bs);ratios=[x['paired_time_ratio'] for x in rows if x['paired_time_ratio'] is not None];growth=total['goals']>=base['goals']+4 or bool(ratios) and statistics.mean(ratios)<=.95
    out=dict(round=i,samples=i*20000,before=base,after=total,per_start=rows,preserved=not violations,violations=violations,six_speed_preserved=speed,growth=growth,paired_initial_state_verified=True,action_noise_zero_verified=True,deployed=False);save(R/f'round{i}-evaluation.json',out)
    if i==3:save(R/'extension-gate.json',dict(extend=not violations and speed and growth,reason='All starts success/fall preserved, S6 time <=1% slower, >=4 goals gain or >=5% paired time gain'))
    print(json.dumps(out,indent=2))
def final():
    reports=[read(p) for p in sorted(R.glob('round*-evaluation.json'))];protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items())
    lines=['잡음 없는 시연 학습 결과','기존 모델에서 초기화한 동일 보정망. PPO0, 확률적 행동 시연0, 모든 평가 행동잡음0. 검증/최종20상태 학습 제외.',f'시연: 기존 수집 TRAIN/fixed 성공64개, 중복 제거 후 {protocol["rows"]}행. 고정 주행 반복이므로64개가 모두 독립적인 경로는 아님.', '2만 시연표본씩 3회. 환경 상호작용 스텝이 아니며 각79 optimizer updates. 기존 모델 미교체.', '동일 시작 상태/seed의64회 고정평가. 각 시작점8회. 보정도착=초/시작점별 경로길이 기반 기준초. 시간은 성공만 집계.', '누적표본 | 성공/64 | 추락 | 평균보정시간']
    b=reports[0]['before'];lines.append(f'기존 | {b["goals"]} | {b["falls"]} | {b["normalized_arrival"]:.3f}')
    for r in reports:
        b=r['after'];lines.append(f'{r["samples"]} | {b["goals"]} | {b["falls"]} | {b["normalized_arrival"]:.3f}')
    for r in reports:
        lines+=['',f'{r["samples"]}표본: 보호={r["preserved"]}, 6번시간={r["six_speed_preserved"]}', '시작점 | 성공 전후/8 | 추락 전후 | 보정시간 전후 | 공동성공 시간비']
        fmt=lambda v:'-' if v is None else f'{v:.3f}'
        for x in r['per_start']:
            a,b=x['before'],x['after'];lines.append(f'{x["spawn"]} | {a["goals"]}->{b["goals"]} | {a["falls"]}->{b["falls"]} | {fmt(a["normalized_arrival"])}->{fmt(b["normalized_arrival"])} | {fmt(x["paired_time_ratio"])}')
    gate=read(R/'extension-gate.json');lines+=['','추가학습 판단: '+json.dumps(gate,ensure_ascii=False),'원본 모델/시연 해시 일치. 자동배포 없음.']
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');save(R/'summary.json',dict(rounds=len(reports),sampled_pairs=len(reports)*20000,environment_training_steps=0,deployed=False,extension_gate=gate,final=reports[-1]));print('Saved report')
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':prepare()
    elif cmd=='train':train(int(sys.argv[2]))
    elif cmd=='analyze':analyze(int(sys.argv[2]))
    elif cmd=='final':final()
