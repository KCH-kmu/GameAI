"""Isolated BC experiment: episode-separated collection, no PPO or deployment."""
import json,hashlib,sys,statistics
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
R=Path('Diagnostics/ImitationOnly'); C=Path('Diagnostics/TeacherCollection')
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    from PrepareTeacherCollection import model
    R.mkdir(exist_ok=False)
    selected={(x['spawn'],x['mode']):x['selected']['model'] for x in read('Diagnostics/TeacherSelection/performance.json')['teachers']}
    labels={s:selected[s,'fixed'] if s<=2 else 'baseline' for s in range(1,9)}
    paths={s:model(l) if l!='baseline' else 'Assets/AIG-Works/MazeProject/Models/MazeIntegrated_r0.onnx' for s,l in labels.items()}
    jobs=[]
    for j,(split,mode) in enumerate([('train','fixed'),('train','high'),('development','high')]):
        entries=[dict(spawn=i%8+1,label=labels[i%8+1],model=paths[i%8+1],seed=83000019+j*10000000+i*100003,mode=mode,case='',repeat=0,compact=False) for i in range(64)]
        jobs.append(dict(run=f'imitation-only/{split}-{mode}',split=split,expected=64,entries=entries))
    save(C/'imitation-only-collect.json',jobs)
    frozen=list(paths.values())+['Assets/AIG-Works/MazeProject/Models/MazeHuman80kRecovered.onnx','Diagnostics/TeacherCollection/boost36-targeted/integration-train-v2.npz']
    save(R/'protocol.json',dict(teacher_per_spawn=labels,hashes={p:sha(p) for p in frozen},ppo=False,steps_unit='sampled demonstration observation/action pairs, not environment transitions',pairs_per_round=20000,first_rounds=3,optional_rounds=2,validation_in_training=False,final20_used=False,noise_unchanged=True,automatic_deployment=False))
    print(labels)
def package():
    data=defaultdict(list);manifest=[];stats=[];seeds=defaultdict(set)
    for job in read(C/'imitation-only-collect.json'):
        files=sorted((C/job['run']).glob('*.json'));assert len(files)==64
        for p in files:
            d=read(p);split=job['split'];seeds[split].add((d['spawn'],d['seed']))
            stats.append(dict(split=split,mode=d['mode'],spawn=d['spawn'],outcome=d['outcome'],seconds=d['seconds']))
            assert not d['teacher'] and not d['source_case']
            if split!='train' or d['outcome']!='Goal':continue
            take=len(manifest);manifest.append(dict(path=str(p),hash=sha(p),take=take,split='train',spawn=d['spawn']))
            for r in d['rows'][2:]:
                assert [len(o) for o in r['observations']]==[250,242]
                action=np.array(r['action']);assert np.max(np.abs(action-np.clip(np.array(r['mean'])+np.array(r['gaussian'])*np.array(r['sigma']),-1,1)))<2e-6
                for k,v in [('rays',r['observations'][0]),('vec',r['observations'][1]),('actions',action),('spawn',d['spawn']),('take',take),('kind',0)]:data[k].append(v)
    assert not seeds['train']&seeds['development']
    # Previously qualified recovery suffixes already remove failed source continuations.
    old=np.load(C/'boost36-targeted/integration-train-v2.npz');ix=np.flatnonzero(old['source_kind']==1)
    offset=10000
    for k in ['rays','vec','actions','spawn']:data[k].extend(old[k][ix])
    data['take'].extend(old['take'][ix]+offset);data['kind'].extend(np.ones(len(ix),dtype=int))
    a={k:np.asarray(v,dtype=np.int32 if k in ['spawn','take','kind'] else np.float32) for k,v in data.items()}
    # Exact duplicate inputs with incompatible directions are quarantined, never averaged.
    seen={};bad=set();unique=[];pairs=set()
    for i in range(len(a['spawn'])):
        key=hashlib.blake2b(np.round(np.r_[a['rays'][i],a['vec'][i]],5).tobytes(),digest_size=16).digest();act=a['actions'][i];pair=(key,np.round(act,4).tobytes())
        if pair in pairs:continue
        pairs.add(pair);unique.append((i,key))
        if key in seen:
            other=seen[key];den=np.linalg.norm(act)*np.linalg.norm(other)
            if den>.0025 and act@other/den<.5:bad.add(key)
        else:seen[key]=act
    keep=[i for i,key in unique if key not in bad];a={k:v[keep] for k,v in a.items()};w=np.zeros(len(keep))
    for s in range(1,9):
        mask=a['spawn']==s;assert np.any(mask&(a['kind']==0))
        kinds=np.unique(a['kind'][mask]);shares={0:.8,1:.2} if len(kinds)==2 else {0:1.}
        for k in kinds:
            takes=np.unique(a['take'][mask&(a['kind']==k)])
            for t in takes:
                z=np.flatnonzero(mask&(a['kind']==k)&(a['take']==t));w[z]=shares[k]/8/len(takes)/len(z)
    a['weight']=w;assert np.isclose(w.sum(),1)
    np.savez_compressed(R/'train.npz',**a)
    save(R/'data-audit.json',dict(manifest=manifest,collection=stats,rows=len(w),recovery_rows=int((a['kind']==1).sum()),quarantined_input_groups=len(bad),exact_duplicates_removed=len(data['spawn'])-len(unique),train_development_seed_overlap=0,validation_excluded=True,hash=sha(R/'train.npz'),note='Near-state conflicts remain possible; rollout evaluation required. Full successful recovery suffixes inherited from approved train-only v2 package.'))
    print('rows',len(w),'new successful episodes',len(manifest),'recovery rows',int((a['kind']==1).sum()))
def train(i):
    import torch
    from MazeIntegratedPolicy import make_policy,export
    from MazeProtectedRecovery import mean_action
    torch.set_num_threads(2);torch.manual_seed(9217)
    assert not (R/f'round{i}.pt').exists()
    assert sha(R/'train.npz')==read(R/'data-audit.json')['hash']
    for p,h in read(R/'protocol.json')['hashes'].items():assert sha(p)==h,p
    if i>=4:assert read(R/'extension-gate.json')['extend']
    initial=torch.load('Diagnostics/IntegratedGrowth/initial-policy.pt',weights_only=False)
    policy=make_policy(initial);opt=torch.optim.Adam([p for p in policy.actor.parameters() if p.requires_grad],lr=1e-4)
    if i>1:
        prev=torch.load(R/f'round{i-1}.pt',weights_only=False);policy.actor.load_state_dict(prev['Policy']);opt.load_state_dict(prev['optimizer']);assert prev['samples']==(i-1)*20000
    a=np.load(R/'train.npz');rng=np.random.default_rng(19007+i);losses=[];used=0;changed=0
    while used<20000:
        n=min(256,20000-used);ix=rng.choice(len(a['weight']),n,p=a['weight']);obs=[torch.tensor(a[k][ix]) for k in ['rays','vec']]
        pred=mean_action(policy.actor,obs);target=torch.tensor(a['actions'][ix]);loss=(pred-target).square().mean()
        before=[p.detach().clone() for p in policy.actor.parameters() if p.requires_grad]
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in policy.actor.parameters() if p.requires_grad],1.);opt.step()
        changed+=int(any(not torch.equal(x,p) for x,p in zip(before,[p for p in policy.actor.parameters() if p.requires_grad])));used+=n;losses.append(float(loss.detach()))
    state=policy.actor.state_dict();changes=[k for k in initial if not torch.equal(initial[k],state[k])];assert changes and all('.correction.' in k for k in changes)
    torch.save(dict(Policy=state,optimizer=opt.state_dict(),samples=i*20000),R/f'round{i}.pt')
    export(state,f'Assets/AIG-Works/MazeProject/Models/MazeImitationOnly_r{i}')
    save(R/f'round{i}-training.json',dict(added_samples=used,total_samples=i*20000,environment_training_steps=0,ppo_updates=0,bc_updates=len(losses),changed_updates=changed,first_loss=losses[0],last_loss=losses[-1],mean_loss=statistics.mean(losses),only_correction_changed=True,noise_unchanged=True))
    jobs=[]
    for mode in ['fixed','low','high','native']:
        entries=[dict(spawn=s%8+1,label=f'bc{i}',model=f'Assets/AIG-Works/MazeProject/Models/MazeImitationOnly_r{i}.onnx',seed=101+s*100000,mode=mode,case='',repeat=0,compact=True) for s in range(64)]
        jobs.append(dict(run=f'imitation-only/eval-r{i}-{mode}',expected=64,entries=entries))
    save(C/f'imitation-only-eval-{i}.json',jobs);print('trained',i,used,changed)
def analyze(i):
    import AnalyzeIntegratedGrowth as old
    original=old.read_round
    def get(j):
        if j==0:return original(0)
        paths=[p for m in old.MODES for p in (C/f'imitation-only/eval-r{i}-{m}').glob('*.json')];assert len(paths)==256
        return [read(p) for p in paths]
    # Use shared paired-rollout metrics without the PPO-specific budget auditor.
    old.read_round=get
    current=get(i);base=get(0);bm={(d['mode'],d['slot']):d for d in base};rows=[];violations=[];six=[]
    for d in current:
        b=bm[d['mode'],d['slot']];assert d['seed']==b['seed'] and d['spawn']==b['spawn'] and d['rows'][0]['observations']==b['rows'][0]['observations']
        for x,y in zip(d['rows'],b['rows']):assert x['gaussian']==y['gaussian'] and x['sigma']==y['sigma']
    for m in old.MODES:
      for s in range(1,9):
        ds=[d for d in current if d['mode']==m and d['spawn']==s];bs=[d for d in base if d['mode']==m and d['spawn']==s];a,b=old.metrics(bs),old.metrics(ds)
        common=[d for d in ds if d['outcome']=='Goal' and bm[m,d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(bm[m,d['slot']]['seconds'] for d in common) if common else None
        newfalls=sum(d['outcome']=='Fall' and bm[m,d['slot']]['outcome']!='Fall' for d in ds)
        if b['goals']<a['goals'] or b['falls']>a['falls'] or newfalls:violations.append(f'{m}/S{s}: goals {a["goals"]}->{b["goals"]}, falls {a["falls"]}->{b["falls"]}, new paired falls {newfalls}')
        row=dict(mode=m,spawn=s,before=a,after=b,common_successes=len(common),paired_time_ratio=ratio);rows.append(row)
        if s==6:six.append(dict(mode=m,paired_time_ratio=ratio,pass_speed=ratio is not None and ratio<=1.01 and not(a['goals']==b['goals'] and b['seconds']>a['seconds']*1.01)))
    totals={m:old.metrics([d for d in current if d['mode']==m]) for m in old.MODES};gain=sum(v['goals'] for v in totals.values())-sum(d['outcome']=='Goal' for d in base)
    growth=gain>=4 or statistics.mean(r['paired_time_ratio'] for r in rows if r['paired_time_ratio'] is not None)<=.95
    result=dict(round=i,samples=i*20000,totals=totals,per_start=rows,six=six,violations=violations,preserved=not violations,growth=growth,goal_gain=gain,paired_state_noise_verified=True,deployed=False)
    save(R/f'round{i}-evaluation.json',result)
    if i==3:save(R/'extension-gate.json',dict(extend=not violations and growth and all(x['pass_speed'] for x in six),reason='All start/noise success/fall protection, S6 speed <=1% slower, >=4 goals gain or >=5% paired speed improvement'))
    print(json.dumps({k:v for k,v in result.items() if k!='per_start'},indent=2))
def final():
    import AnalyzeIntegratedGrowth as old
    reports=[read(p) for p in sorted(R.glob('round*-evaluation.json'))]
    baseline=read('Diagnostics/IntegratedGrowth/baseline/comparison.json')
    audit=read(R/'data-audit.json');protocol=read(R/'protocol.json')
    unchanged=all(sha(p)==h for p,h in protocol['hashes'].items());assert unchanged
    lines=['시연 전용 학습 실험 결과',
      'PPO 업데이트 0, 추가 환경 학습 스텝 0. 회차당 시연 센서/행동 표본 20,000개 사용. 회차마다 79 optimizer updates. 기존 모델과 잡음 표준편차 유지.',
      '기존 모델과 같은 출력의 보정망으로 시작. 이번 실험은 처음부터 새 네트워크를 만드는 실험이 아니며, 기존 본체를 고정한 BC 보정 실험이다.',
      '정상 주행은 시작점별 단일 교사. 1 oldlate, 2 local, 3~8 기존 baseline. 각 시작점 동일 확률, 정상 80%/기존 승인 복구 20%(복구 없는 시작점은 정상100%), 에피소드 균형 샘플링.',
      '각 조건 8시작점 x8회. fixed 잡음0 / low 표준편차.003 / high 약.129 / native 약.335. 같은 센서초기상태 및 잡음열 검증.',
      '평가 seed는 이전 실험과 같은 비교용 개발검증 세트이며 미사용 최종검증세트가 아니다. 최종20상태는 이번에도 사용하지 않았다.',
      '보정도착시간=성공주행 초/시작점별 경로길이 기반 기준초. 실패는 시간평균 제외. 공동성공 시간비와 성공률 함께 판단.',
      f'새 학습 성공 주행 {len(audit["manifest"])}개, 최종 학습행 {audit["rows"]}, 복구행 {audit["recovery_rows"]}, 겹친 입력 충돌 격리 {audit["quarantined_input_groups"]}개.',
      '정확히 같은 입력의 상충 행동만 격리했으며, 근접 상태의 모든 충돌이 해소됐다는 뜻은 아니다.',
      '', '시점 | 고정/64 | 저잡음/64 | 기존잡음/64 | 큰잡음/64 | 추락(동일 순서)']
    for name,r in [('baseline',baseline)]+[(str(r['samples'])+' demonstration pairs',r) for r in reports]:
        lines.append(name+' | '+' | '.join(str(r['totals'][m]['goals']) for m in old.MODES)+' | '+str([r['totals'][m]['falls'] for m in old.MODES]))
    for r in reports:
        lines+=['',f'시연 표본 {r["samples"]}: 보호통과={r["preserved"]}, 성장={r["growth"]}', '시작점 | 조건 | 성공 전후/8 | 추락 전후 | 보정도착 전후 | 공동성공 시간비']
        for x in r['per_start']:
            a,b=x['before'],x['after'];fmt=lambda v:'-' if v is None else f'{v:.3f}'
            lines.append(f'{x["spawn"]} | {x["mode"]} | {a["goals"]}->{b["goals"]} | {a["falls"]}->{b["falls"]} | {fmt(a["normalized_arrival"])}->{fmt(b["normalized_arrival"])} | {fmt(x["paired_time_ratio"])}')
        lines+=['6번: '+json.dumps(r['six'],ensure_ascii=False),'위반: '+json.dumps(r['violations'],ensure_ascii=False)]
    if (R/'gradient-conflicts.json').exists():
        g=read(R/'gradient-conflicts.json');lines+=['','TRAIN 초기모델 기울기 점검: '+json.dumps(g['within_spawn'],ensure_ascii=False),f'시작점간 음수 방향쌍 {sum(x["cosine"]<0 for x in g["cross_spawn"])}/28. 표본 기반 국소 충돌이며 단독 인과 증명은 아님.']
    if (R/'heldout-action-audit.json').exists():
        h=read(R/'heldout-action-audit.json');lines+=['별도 신규 검증 성공 에피소드 행동오차: '+json.dumps(h['results'],ensure_ascii=False),'위 검증 오차를 최적화에 사용하지 않음. 성공률 평가는 동일 잡음 실제 주행으로 별도 판단.']
    gate=read(R/'extension-gate.json');lines+=['','추가2회 판단: '+json.dumps(gate,ensure_ascii=False),'기존 모델/시연 해시 유지: '+str(unchanged),'기존 모델을 교체하지 않음. 임시 수집/평가 씬 자동 정리.']
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8')
    save(R/'summary.json',dict(rounds=len(reports),demonstration_samples=len(reports)*20000,environment_training_steps=0,ppo_updates=0,original_models_unchanged=unchanged,deployed=False,extension=gate,final=reports[-1]))
    print('Saved',R/'report-ko.txt')
if __name__=='__main__':
    command=sys.argv[1]
    if command=='prepare':prepare()
    elif command=='package':package()
    elif command=='train':train(int(sys.argv[2]))
    elif command=='analyze':analyze(int(sys.argv[2]))
    elif command=='final':final()
