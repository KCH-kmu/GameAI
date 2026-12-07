"""Frozen accepted policy plus an independently trained, compact-support recovery head.

All support statistics use TRAIN episodes only. Evaluation states never enter fitting.
No spawn/route input; input is existing frozen sensor and motion-history features.
"""
import copy, json, sys, shutil, statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
from MazeScopedCorrection import policy, features, farthest, export_policy
from MazeScopedReplayData import read, save, sha, entries, job, C, M
from MazeAppliedMovementLoss import applied_movement

R=Path('Diagnostics/IsolatedRecovery')
torch.set_num_threads(2)

class IsolatedMean(nn.Module):
    def __init__(self, accepted, support):
        super().__init__(); self.accepted=accepted; self.in_features=accepted.in_features; self.out_features=2
        for k in ['normal','normal_radius2','repair','radius2']:self.register_buffer(k,support[k])
        self.recovery_head=nn.Sequential(nn.Linear(self.in_features,64),nn.Tanh(),nn.Linear(64,2))
        nn.init.zeros_(self.recovery_head[-1].weight);nn.init.zeros_(self.recovery_head[-1].bias)
    def gate(self,x):
        z=torch.tanh(x)
        nd=torch.clamp((z*z).sum(-1,keepdim=True)+(self.normal*self.normal).sum(-1).unsqueeze(0)-2*z@self.normal.T,min=0)/z.shape[-1]
        dn=(nd/self.normal_radius2.unsqueeze(0)).min(-1,keepdim=True).values
        dr=self.accepted.distances(z,self.repair)
        # A finite exclusion tube around normal TRAIN trajectories, not a soft loss.
        exclusion=torch.clamp((dn-1)/3,0,1)
        support=torch.clamp(2-dr/self.radius2,0,1)
        return exclusion*support
    def forward(self,x):
        return self.accepted(x)+self.gate(x)*.9*torch.tanh(self.recovery_head(torch.tanh(x)))

def build():
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05)
    p.actor.action_model._continuous_distribution.mu=IsolatedMean(p.actor.action_model._continuous_distribution.mu,torch.load(R/'support.pt',weights_only=False))
    for n,v in p.actor.named_parameters():v.requires_grad_('.recovery_head.' in n)
    return p

def init():
    R.mkdir(exist_ok=False);(R/'preserved').mkdir()
    paths=[M,'Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx','Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity','MazeAppliedMovementLoss.py','Diagnostics/ScopedCorrection/dense-support.pt','Diagnostics/MovementLossAB/after/round3.pt']
    for path in paths:shutil.copy2(path,R/'preserved'/Path(path).name)
    save(R/'protocol.json',dict(hashes={p:sha(p) for p in paths},first_rounds=5,samples_each=20000,extension_rounds=2,extension_samples_each=50000,noise=0,environment_training_steps=0,unit='sampled demonstration pairs',validation_in_training=False,final20_used=False,normal_time_tolerance=1.01,extension_min_new_goals=4,automatic_deployment=False))
    # Independent adversarial perturbations: near-normal through strong off-path actions.
    ds={read(p)['slot']:read(p) for p in (C/'scoped-replay/normal-validation').glob('*.json')};ee=[]
    for slot in range(64):
        d=ds[slot];rr=d['rows'];group=slot//8;fraction=[.2,.35,.55,.75][group%4]
        ix=next(i for i,r in enumerate(rr) if r['t']>=d['seconds']*fraction);prefix=copy.deepcopy(rr[:ix]);strength=[.05,.15,.3,.6][group%4];sign=1 if group<4 else -1
        for r in prefix[-6:]:
            a=np.array(r['action']);r['action']=((1-strength)*a+strength*sign*np.array([-a[1],a[0]])).tolist()
        cid=f'IR-ADV-S{d["spawn"]}-E{slot}';path=R/'perturb'/f'{cid}.json'
        save(path,dict(case_id=cid,spawn=d['spawn'],seed=d['seed'],slot=slot,center=[rr[ix]['position'][0],rr[ix]['position'][2]],snapshot=rr[ix],prefix=prefix,noise='fixed',note='Adversarial evaluation only; not a matched snapshot until captured.'))
        ee.append(dict(spawn=d['spawn'],seed=d['seed'],model=M,label='baseline',mode='fixed',case=str(path),repeat=0,compact=False))
    job('isolated-adversarial-baseline.json',[dict(run='isolated/adversarial-baseline',expected=64,entries=ee)])
    print('Preserved accepted policy; prepared64 adversarial evaluation cases')

def data():
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05)
    audit=read('Diagnostics/ScopedReplay/data-audit.json');records=[]
    for path in sorted((C/'scoped-replay/normal-train').glob('*.json')):records.append((path,0))
    for s in audit['selected']:assert s['split']=='train';records.append((Path(s['path']),1))
    arrays={k:[] for k in ['features','base','action','spawn','kind','episode']};manifest=[]
    for ei,(path,kind) in enumerate(records):
        d=read(path);assert d['outcome']=='Goal';rr=[r for r in d['rows'] if r['phase']=='model_recovery'] if kind else d['rows'][2:]
        manifest.append(dict(path=str(path),sha256=sha(path),kind=kind,case_id=d['case_id']))
        for j in range(0,len(rr),256):
            rows=rr[j:j+256];x,y=features(p,[torch.tensor(np.array([r['observations'][i] for r in rows]),dtype=torch.float32) for i in [0,1]])
            for k,v in [('features',x.numpy()),('base',y.numpy()),('action',np.array([r['action'] for r in rows])),('spawn',np.full(len(rows),d['spawn'])),('kind',np.full(len(rows),kind)),('episode',np.full(len(rows),ei))]:arrays[k].append(v)
    a={k:np.concatenate(v).astype(np.int32 if k in ['spawn','kind','episode'] else np.float32) for k,v in arrays.items()}
    x=torch.tensor(a['features']);z=torch.tanh(x)
    # Keep unique normal samples, avoiding loss of narrow corners to prototype thinning.
    normal_all=z[a['kind']==0];normal=farthest(normal_all,1024)
    coverage=torch.zeros(len(normal))
    for zz in normal_all.split(256):
        distances=torch.cdist(zz,normal).square()/z.shape[-1];dd,ii=distances.min(1)
        for idx in ii.unique():coverage[idx]=torch.maximum(coverage[idx],dd[ii==idx].max())
    normal_radius2=(coverage.sqrt()+.0051).square()
    repair=farthest(z[a['kind']==1],384)
    mu=p.actor.action_model._continuous_distribution.mu
    with torch.no_grad():
        dist=torch.cat([mu.distances(v,repair) for v in z[a['kind']==1].split(256)]);radius=dist.quantile(.95).clamp_min(.0001)
    torch.save(dict(normal=normal,normal_radius2=normal_radius2,repair=repair,radius2=radius),R/'support.pt')
    q=build();m=q.actor.action_model._continuous_distribution.mu
    with torch.no_grad():gate=torch.cat([m.gate(v) for v in x.split(256)]).numpy().flatten()
    a['gate']=gate;w=np.zeros(len(gate));active=(a['kind']==1)&(gate>.01)
    active_starts=np.unique(a['spawn'][active]);assert len(active_starts)>0
    for s in active_starts:
        episodes=np.unique(a['episode'][active&(a['spawn']==s)])
        for ep in episodes:
            ix=np.flatnonzero(active&(a['spawn']==s)&(a['episode']==ep));w[ix]=1/len(active_starts)/len(episodes)/len(ix)
    a['weight']=w;np.savez_compressed(R/'train.npz',**a)
    # Exact zero gate prevents any finite recovery coefficients from leaking here.
    normal_false=int((gate[a['kind']==0]>0).sum());assert normal_false==0
    rng=np.random.default_rng(419);probes=x[a['kind']==0][::8];near=[]
    with torch.no_grad():
        for rms in [.001,.003,.005,.01]:
            zz=torch.tanh(probes);delta=torch.tensor(rng.normal(size=zz.shape),dtype=torch.float32);delta=delta/delta.square().mean(1,keepdim=True).sqrt()*rms
            xx=torch.atanh((zz+delta).clamp(-.99999,.99999));gg=m.gate(xx);near.append(dict(feature_rms=rms,n=len(xx),active=int((gg>0).sum()),max_gate=float(gg.max())))
    save(R/'data-audit.json',dict(rows=len(gate),normal_rows=int((a['kind']==0).sum()),recovery_rows=int((a['kind']==1).sum()),trainable_recovery_rows=int(active.sum()),normal_centers=len(normal),repair_centers=len(repair),radius2=float(radius),normal_gate_false_positives=normal_false,synthetic_feature_probes=near,manifest=manifest,training_sha256=sha(R/'train.npz'),per_start=[dict(spawn=s,active_recovery=int((active&(a['spawn']==s)).sum())) for s in range(1,9)]))
    export_policy(q,'Assets/AIG-Works/MazeProject/Models/MazeIsolated_r0');torch.save(dict(Policy=q.actor.state_dict(),sampled_pairs=0),R/'initial.pt')
    print('Independent head initialized; normal activation0;',len(normal),'normal centers;',int(active.sum()),'trainable recovery rows')

def capture():
    paths=list((C/'isolated/adversarial-baseline').glob('*.json'));assert len(paths)==64;cases=[]
    for path in paths:
        d=read(path);rr=d['rows'];ix=next(i for i,r in enumerate(rr) if r['phase']=='model_recovery');r=rr[ix];cp=R/'adversarial-cases'/f'{d["case_id"]}.json'
        save(cp,dict(case_id=d['case_id'],spawn=d['spawn'],slot=d['slot'],seed=d['seed'],center=[r['position'][0],r['position'][2]],snapshot=r,prefix=rr[:ix],noise='fixed',reachable_from_spawn=True))
        cases.append(dict(path=str(cp),baseline=str(path),spawn=d['spawn'],slot=d['slot'],seed=d['seed']))
    save(R/'adversarial-cases.json',cases);plans(0)

def adversarial_audit():
    p=build();mu=p.actor.action_model._continuous_distribution.mu;rows=[]
    for path in sorted((C/'scoped-replay/normal-validation').glob('*.json')):
        d=read(path);gg=[]
        for j in range(0,len(d['rows']),256):
            rr=d['rows'][j:j+256];x,y=features(p,[torch.tensor(np.array([r['observations'][k] for r in rr]),dtype=torch.float32) for k in [0,1]])
            with torch.no_grad():gg.extend(mu.gate(x).flatten().tolist())
        rows.append(dict(spawn=d['spawn'],slot=d['slot'],n=len(gg),active=sum(g>0 for g in gg),max_gate=max(gg)))
    out=dict(normal_validation_rows=sum(r['n'] for r in rows),false_activations=sum(r['active'] for r in rows),max_gate=max(r['max_gate'] for r in rows),rows=rows,fit_to_validation=False,meaning='Even arbitrary finite recovery coefficients cannot change recorded normal states if gate=0. Does not guarantee unseen states.')
    save(R/'adversarial-audit.json',out);print({k:v for k,v in out.items() if k!='rows'})

def plans(i):
    model=f'Assets/AIG-Works/MazeProject/Models/MazeIsolated_r{i}.onnx';jobs=[dict(run=f'isolated/r{i}-normal',expected=64,entries=entries(model,f'r{i}',180000001,True))]
    for label,cs in [('recovery',[c for c in read('Diagnostics/ScopedReplay/cases.json') if c['split']=='validation'])]:
        ee=[dict(skip=True) for _ in range(64)]
        for c in cs:ee[c['slot']]=dict(spawn=c['spawn'],seed=c['seed'],model=model,label=f'r{i}',mode='fixed',case=c['path'],repeat=0,compact=True)
        jobs.append(dict(run=f'isolated/r{i}-{label}',expected=len(cs),entries=ee))
    job(f'isolated-standard-eval-{i}.json',jobs)

def train(i):
    assert 1<=i<=7
    if i<=5:n=20000
    else:
        assert read(R/'extension.json')['extend'];n=50000
    assert read(R/'r0/evaluation.json')['preservation_passed']
    assert read(R/'adversarial-audit.json')['false_activations']==0
    for path,h in read(R/'protocol.json')['hashes'].items():assert sha(path)==h,path
    p=build();mu=p.actor.action_model._continuous_distribution.mu;opt=torch.optim.Adam(mu.recovery_head.parameters(),lr=.0003)
    # Rejected candidates never become the parent of the next round.
    accepted=[j for j in range(1,i) if read(R/f'r{j}/evaluation.json')['preservation_passed']]
    parent=max(accepted) if accepted else 0;ck=torch.load(R/f'r{parent}/checkpoint.pt' if parent else R/'initial.pt',weights_only=False);p.actor.load_state_dict(ck['Policy'])
    if parent:opt.load_state_dict(ck['optimizer'])
    old={k:v.clone() for k,v in p.actor.state_dict().items()};a=np.load(R/'train.npz');assert sha(R/'train.npz')==read(R/'data-audit.json')['training_sha256']
    rng=np.random.default_rng(601+i);used=updates=changed=0;losses=[];indexes=[];folder=R/f'r{i}';folder.mkdir(exist_ok=False)
    while used<n:
        ids=rng.choice(len(a['weight']),min(256,n-used),p=a['weight']);indexes.extend(ids.tolist());x=torch.tensor(a['features'][ids]);base=torch.tensor(a['base'][ids]);g=torch.tensor(a['gate'][ids,None]);target=torch.tensor(a['action'][ids])
        pred=base+g*.3*torch.tanh(mu.recovery_head(torch.tanh(x)));loss=(applied_movement(pred)-applied_movement(target)).square().mean();before=[v.detach().clone() for v in mu.recovery_head.parameters()]
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(mu.recovery_head.parameters(),1.);opt.step();changed+=int(any(not torch.equal(v,b) for v,b in zip(mu.recovery_head.parameters(),before)));used+=len(ids);updates+=1;losses.append(float(loss.detach()))
        if used>=n//2 and not (folder/'intermediate.pt').exists():torch.save(dict(Policy=p.actor.state_dict(),round_samples=used),folder/'intermediate.pt')
    state=p.actor.state_dict();diff=[k for k in state if not torch.equal(state[k],old[k])];assert diff and all('.recovery_head.' in k for k in diff)
    total=sum(read(R/f'r{j}/training.json')['samples'] for j in range(1,i))+used
    torch.save(dict(Policy=state,optimizer=opt.state_dict(),sampled_pairs=ck['sampled_pairs']+used),folder/'checkpoint.pt');np.save(folder/'sample-indices.npy',indexes)
    save(folder/'training.json',dict(samples=used,cumulative_experiment_samples=total,parent_round=parent,lineage_samples=ck['sampled_pairs']+used,optimizer_updates=updates,changed_updates=changed,mean_loss=statistics.mean(losses),frozen_accepted_policy_unchanged=True,environment_training_steps=0,ppo_updates=0))
    export_policy(p,f'Assets/AIG-Works/MazeProject/Models/MazeIsolated_r{i}');plans(i);print('Round',i,'parent',parent,'samples',used,'updates',updates,'loss',statistics.mean(losses))

def analyze(i):
    from AnalyzeIntegratedGrowth import metrics
    baseline={'normal':{d['slot']:d for d in [read(p) for p in (C/'scoped-replay/normal-validation').glob('*.json')]},'recovery':{d['slot']:d for d in [read(p) for p in (C/'scoped-replay/recovery-current').glob('*.json')]}}
    report=dict(round=i,groups={},violations=[],deployed=False)
    for label,n in [('normal',64),('recovery',16)]:
        ds=[read(p) for p in (C/f'isolated/r{i}-{label}').glob('*.json')];assert len(ds)==n
        bm=baseline[label];paired=[bm[d['slot']] for d in ds];rows=[]
        for d in ds:
            b=bm[d['slot']];assert d['seed']==b['seed'];assert all(max(abs(v) for v in r['sigma'])==0 for r in d['rows'])
            if label=='normal':assert d['rows'][0]['observations']==b['rows'][0]['observations']
            else:assert d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
        for s in range(1,9):
            sub=[d for d in ds if d['spawn']==s];bs=[bm[d['slot']] for d in sub];a,b=metrics(bs),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and bm[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(bm[d['slot']]['seconds'] for d in common) if common else None
            lost=sum(bm[d['slot']]['outcome']=='Goal' and d['outcome']!='Goal' for d in sub);newfalls=sum(d['outcome']=='Fall' and bm[d['slot']]['outcome']!='Fall' for d in sub)
            if lost or newfalls or label=='normal' and (ratio is None or ratio>1.01):report['violations'].append(f'{label}/S{s}:lost={lost},newfalls={newfalls},time_ratio={ratio}')
            rows.append(dict(spawn=s,before=a,after=b,paired_time_ratio=ratio,lost_successes=lost,new_falls=newfalls))
        report['groups'][label]=dict(before=metrics(paired),after=metrics(ds),per_start=rows,escaped_before=sum(bm[d['slot']]['escape_seconds']<120 for d in ds),escaped_after=sum(d['escape_seconds']<120 for d in ds))
    report['preservation_passed']=not report['violations'];report['new_goals']=sum(v['after']['goals']-v['before']['goals'] for k,v in report['groups'].items() if k!='normal')
    report['growth']=report['preservation_passed'] and report['new_goals']>=2
    save(R/f'r{i}/evaluation.json',report);print(json.dumps(dict(round=i,counts={k:v['after'] for k,v in report['groups'].items()},preserved=report['preservation_passed'],gain=report['new_goals'],violations=report['violations']),indent=2))
    if i==5:
        # Latest accepted checkpoint must improve over baseline; use repeated eval as development, not final test.
        reports=[read(R/f'r{j}/evaluation.json') for j in range(1,6)];accepted=[r for r in reports if r['preservation_passed']];last=accepted[-1] if accepted else None
        save(R/'extension.json',dict(extend=bool(last and last['growth']),selected_round=last['round'] if last else 0,reason='No lost paired successes or new falls, all normal times <=1% regression, >=2 additional goals in existing16 recovery cases. No new perturbations. Development validation, not final holdout.'))

def final():
    protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items())
    rs=[read(p) for p in sorted(R.glob('r*/evaluation.json'))];ts=[read(p) for p in sorted(R.glob('r*/training.json'))]
    # Verify manifest partition and frozen accepted tensors, not just file names.
    manifest=read(R/'data-audit.json')['manifest'];validation_ids={c['case_id'] for c in read('Diagnostics/ScopedReplay/cases.json') if c['split']=='validation'}
    assert all(m['case_id'] not in validation_ids and 'isolated/' not in m['path'].replace('\\','/') for m in manifest)
    assert all(sha(m['path'])==m['sha256'] for m in manifest)
    initial=torch.load(R/'initial.pt',weights_only=False)['Policy']
    for cp in R.glob('r*/checkpoint.pt'):
        st=torch.load(cp,weights_only=False)['Policy'];assert all(torch.equal(v,st[k]) for k,v in initial.items() if '.recovery_head.' not in k)
    save(R/'summary.json',dict(original_hashes_preserved=True,training_samples=sum(t['samples'] for t in ts),optimizer_updates=sum(t['optimizer_updates'] for t in ts),environment_training_steps=0,final20_used=False,validation_in_training=False,excluded_new_adversarial_cases=64,frozen_accepted_tensors_verified=True,deployed=False,extension=read(R/'extension.json') if (R/'extension.json').exists() else None,evaluations=rs))
    lines=['독립 복구망: 이론 반례 검토 및 단계 학습 결과','기존 성공 정책 전체 동결. 새 복구망만 학습. 정상 TRAIN 주변 배제 + 복구 TRAIN 특징 범위에서 활성화. 정체 판정기/히스테리시스 완성본이 아닌 제한적 지원영역 실험.', '잡음0, 모든 회차 기존 정상64/복구16 개발검증. 추가 교란64사례는 오해로 수집했으며 학습/성장판정 제외. 최종20상태 미사용. 시연표본 수와 환경스텝은 다름.','회차 | 정상/64 | 복구/16 | 전체추락 | 보호 | 추가성공']
    for r in rs:
        g=r['groups'];lines.append(f'{r["round"]} | {g["normal"]["after"]["goals"]} | {g["recovery"]["after"]["goals"]} | {sum(x["after"]["falls"] for x in g.values())} | {r["preservation_passed"]} | {r["new_goals"]}')
    for r in rs:
        lines+=['',f'회차{r["round"]}: 시작점 | 정상성공/8 | 정상추락 | 보정도착시간 | 기존시간비 | 복구성공/2 | 복구추락']
        for n,rec in zip(r['groups']['normal']['per_start'],r['groups']['recovery']['per_start']):
            a=n['after'];b=rec['after'];lines.append(f'{n["spawn"]} | {a["goals"]} | {a["falls"]} | {a["normalized_arrival"]} | {n["paired_time_ratio"]} | {b["goals"]} | {b["falls"]}')
    lines+=['','각 회차 학습 집계:']+[json.dumps(t,ensure_ascii=False) for t in ts]
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');print('Summary saved; accepted originals unchanged')

if __name__=='__main__':
    if sys.argv[1] in ['train','analyze','plans']:globals()[sys.argv[1]](int(sys.argv[2]))
    else:globals()[sys.argv[1]]()
