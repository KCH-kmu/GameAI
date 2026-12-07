"""Inference-only support gate on a frozen learned residual; no route/spawn input."""
import json,hashlib,sys,statistics
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from MazeIntegratedPolicy import make_policy
from MazeLocalRecoveryModel import export_policy
from MazeProtectedRecovery import mean_action
from MazeAppliedMovementLoss import applied_movement
R=Path('Diagnostics/ScopedCorrection');C=Path('Diagnostics/TeacherCollection')
STATE='Diagnostics/MovementLossAB/after/round3.pt'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class ScopedMean(nn.Module):
    def __init__(self,source,data,margin):
        super().__init__();self.base=source.base;self.correction=source.correction;self.in_features=source.in_features;self.out_features=2;self.margin=margin
        self.register_buffer('positive',data['positive']);self.register_buffer('negative',data['negative']);self.register_buffer('radius2',data['radius2'])
    def distances(self,x,c):
        return torch.clamp((x*x).sum(-1,keepdim=True)+(c*c).sum(-1).unsqueeze(0)-2*x@c.T,min=0).min(-1,keepdim=True).values/x.shape[-1]
    def gate(self,x):
        z=torch.tanh(x);dp=self.distances(z,self.positive);dn=self.distances(z,self.negative)
        confidence=(dn-dp)/(dn+dp+1e-8)
        support=torch.clamp(2-dp/self.radius2,min=0,max=1)
        return torch.clamp(confidence/self.margin,min=0,max=1)*support
    def forward(self,x):return self.base(x)+self.gate(x)*.9*torch.tanh(self.correction(torch.tanh(x)))
def policy(data,margin):
    p=make_policy(torch.load(STATE,weights_only=False)['Policy']);p.actor.action_model._continuous_distribution.mu=ScopedMean(p.actor.action_model._continuous_distribution.mu,data,margin)
    for v in p.actor.parameters():v.requires_grad_(False)
    return p
def prepare():
    R.mkdir(exist_ok=False);models={s:('Assets/AIG-Works/MazeProject/Models/MazeMovementAB_after_r3.onnx' if s<=5 else 'Assets/AIG-Works/MazeProject/Models/MazeMovementAB_baseline.onnx') for s in range(1,9)}
    entries=[dict(spawn=i%8+1,label='corrected' if i%8<5 else 'base',model=models[i%8+1],seed=99100003+i*100003,mode='fixed',case='',repeat=0,compact=False) for i in range(64)]
    save(C/'scoped-source.json',[dict(run='scoped/source',expected=64,entries=entries)])
    files=[STATE,'Diagnostics/IntegratedGrowth/initial-policy.pt','MazeAppliedMovementLoss.py','MazeScopedCorrection.py','Assets/AIG-Works/MazeProject/Models/MazeHuman80kRecovered.onnx']+list(set(models.values()))
    save(R/'protocol.json',dict(hashes={p:sha(p) for p in files},optimizer_steps=0,training_samples=0,split='slots0..31 support calibration; slots32..63 heldout diagnostic only',features='tanh frozen latent256 + motion-history10',runtime_spawn_input=False,runtime_route=False,corrected_reference='1..5 corrected round3;6..8 baseline',prototype_selection='deterministic farthest-point,96 per spawn,calibration only',predeclared_margins=[.05,.2],validation_used_for_support=False,final20_used=False,deployed=False))
    print('Prepared new 32 calibration +32 diagnostic episodes')
def features(p,obs):
    box=[];h=p.actor.action_model._continuous_distribution.mu.register_forward_pre_hook(lambda m,args:box.append(args[0].detach()))
    with torch.no_grad():pred=mean_action(p.actor,obs)
    h.remove();return box[0],pred
def farthest(z,n):
    # Cover observed sensor features without optimizing policy parameters.
    n=min(n,len(z));ids=[0];d=((z-z[0])**2).sum(1)
    for _ in range(1,n):
        i=int(d.argmax());ids.append(i);d=torch.minimum(d,((z-z[i])**2).sum(1))
    return z[ids]
def build():
    torch.set_num_threads(2);manifest=[];arrays=defaultdict(list);p=make_policy(torch.load(STATE,weights_only=False)['Policy'])
    paths=sorted((C/'scoped/source').glob('*.json'));assert len(paths)==64
    for path in paths:
        d=read(path);split='calibration' if d['slot']<32 else 'diagnostic';assert not d['teacher'] and not d['source_case'];assert d['outcome']=='Goal',(d['spawn'],d['slot'],d['outcome'])
        manifest.append(dict(path=str(path),sha256=sha(path),spawn=d['spawn'],slot=d['slot'],split=split))
        for r in d['rows']:
            assert [len(o) for o in r['observations']]==[250,242]
            for k,v in [('rays',r['observations'][0]),('vec',r['observations'][1]),('spawn',d['spawn']),('slot',d['slot']),('mean',r['mean']),('action',r['applied_movement']),('time',r['t'])]:arrays[k].append(v)
    a={k:np.asarray(v,dtype=np.int32 if k in ['spawn','slot'] else np.float32) for k,v in arrays.items()};np.savez_compressed(R/'source.npz',**a);save(R/'source-manifest.json',manifest)
    xs=[];preds=[]
    for j in range(0,len(a['spawn']),512):
        x,y=features(p,[torch.tensor(a[k][j:j+512]) for k in ['rays','vec']]);xs.append(x);preds.append(y)
    x=torch.cat(xs);pred=torch.cat(preds);z=torch.tanh(x);centers={s:farthest(z[(a['spawn']==s)&(a['slot']<32)],96) for s in range(1,9)}
    data={'positive':torch.cat([centers[s] for s in range(1,6)]),'negative':torch.cat([centers[s] for s in range(6,9)])}
    positive=z[(a['spawn']<=5)&(a['slot']<32)];dist=torch.cdist(positive,data['positive']).square().min(1).values/z.shape[1];data['radius2']=dist.max().clamp_min(1e-5)*1.5
    torch.save(data,R/'support.pt');reports=[]
    for margin in [.05,.2]:
        label='wide' if margin==.05 else 'strict';q=policy(data,margin);mu=q.actor.action_model._continuous_distribution.mu
        with torch.no_grad():
            gate=mu.gate(x).flatten().numpy();candidate=mu(x)/3;baseline=mu.base(x)/3
            reference=torch.where(torch.tensor(a['spawn']<=5).unsqueeze(1),pred,baseline)
            error=(applied_movement(candidate)-applied_movement(reference)).norm(dim=1).numpy()
        rows=[]
        for split,mask in [('calibration',a['slot']<32),('diagnostic',a['slot']>=32)]:
          for s in range(1,9):
            m=mask&(a['spawn']==s);rows.append(dict(split=split,spawn=s,n=int(m.sum()),mean_gate=float(gate[m].mean()),full_gate_fraction=float((gate[m]>.99999).mean()),zero_gate_fraction=float((gate[m]<1e-7).mean()),max_action_error=float(error[m].max()),mean_action_error=float(error[m].mean())))
        export_policy(q,f'Assets/AIG-Works/MazeProject/Models/MazeScoped_{label}');reports.append(dict(label=label,margin=margin,rows=rows))
    # Quantify the currently global residual's changes on baseline success states.
    err=(applied_movement(pred)-applied_movement(torch.tensor(a['mean']))).norm(dim=1).numpy()
    save(R/'scope-audit.json',dict(optimizer_steps=0,calibration_only_support=True,positive_centers=len(data['positive']),negative_centers=len(data['negative']),radius2=float(data['radius2']),global_correction_error_on_base678={str(s):dict(mean=float(err[a['spawn']==s].mean()),max=float(err[a['spawn']==s].max())) for s in [6,7,8]},candidates=reports))
    jobs=[]
    for label in ['wide','strict']:
        entries=[dict(spawn=i%8+1,label=label,model=f'Assets/AIG-Works/MazeProject/Models/MazeScoped_{label}.onnx',seed=101+i*100000,mode='fixed',case='',repeat=0,compact=True) for i in range(64)]
        jobs.append(dict(run=f'scoped/eval-{label}',expected=64,entries=entries))
    save(C/'scoped-evaluate.json',jobs);print('Built frozen candidates; zero optimizer updates',float(data['radius2']))
def analyze():
    from AnalyzeIntegratedGrowth import metrics
    base=[read(p) for p in (C/'movement-loss-ab/baseline-r0').glob('*.json')];corrected=[read(p) for p in (C/'movement-loss-ab/after-r3').glob('*.json')]
    refs={d['slot']:d for d in base if d['spawn']>=6};refs.update({d['slot']:d for d in corrected if d['spawn']<=5});reports=[]
    for label in ['wide','strict']:
        files=list((C/f'scoped/eval-{label}').glob('*.json'));assert len(files)==64;ds=[read(p) for p in files];rows=[];violations=[]
        for d in ds:
            b=refs[d['slot']];assert d['seed']==b['seed'] and d['rows'][0]['observations']==b['rows'][0]['observations'];assert all(max(abs(v) for v in r['sigma'])==0 for r in d['rows'])
        for s in range(1,9):
            sub=[d for d in ds if d['spawn']==s];a,b=metrics([d for d in refs.values() if d['spawn']==s]),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and refs[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(refs[d['slot']]['seconds'] for d in common) if common else None
            ok=b['goals']>=a['goals'] and b['falls']<=a['falls'] and len(common)==a['goals'];time_ok=ratio is not None and ratio<=1.01
            if not ok or (s<=5 or s==6) and not time_ok:violations.append(s)
            rows.append(dict(spawn=s,reference=a,candidate=b,common_successes=len(common),paired_time_ratio=ratio,success_preserved=ok,time_preserved=time_ok))
        r=dict(label=label,totals=metrics(ds),per_start=rows,violations=violations,ready=not violations,optimizer_steps=0,deployed=False);save(R/f'{label}-evaluation.json',r);reports.append(r)
    protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items())
    save(R/'summary.json',dict(optimizer_steps=0,training_samples=0,loss_unchanged=True,original_models_unchanged=True,ready_candidates=[r['label'] for r in reports if r['ready']],deployed=False,candidates=reports))
    lines=['보정 범위 제한 검증','추가 학습/optimizer update 0. 기존 가중치와 수정 손실 보존. TRAIN 역할의 새 calibration32개에서 센서 특징 중심만 선정. 나머지32개는 진단에만 사용. 최종20상태 미사용.',
      'runtime은 시작점번호/정답방향/경로 없이 tanh(latent256+motion-history10)의 보정필요/기본유지 특징까지의 거리를 이용한다. 관측범위 밖에서 기존 기본모델을 사용. 정책 두 출력을 혼합하는 gate이며 경로 추종기가 아님.',
      '보호 기준:1~5번은 수정후60k 모델의 성공과 공동성공 시간(1%허용),6~8번은 기존 기본모델 성공/추락,6번은 기존 도착시간(1%허용). 단순 gate는 모든 미래 상태에서 보존을 보장하지 않는다.',
      '고정잡음0, 각시작점8회. 동일 개발검증 상태/seed. 보정시간=성공초/시작점별 기준초.']
    for r in reports:
        lines+=['',f'{r["label"]}: 성공{r["totals"]["goals"]}/64 추락{r["totals"]["falls"]} 준비={r["ready"]}', '시작점 | 기준/후보 성공 | 기준/후보 보정시간 | 공동성공 시간비']
        fmt=lambda v:'-' if v is None else f'{v:.3f}'
        for x in r['per_start']:
            a,b=x['reference'],x['candidate'];lines.append(f'{x["spawn"]} | {a["goals"]}/{b["goals"]} | {fmt(a["normalized_arrival"])}/{fmt(b["normalized_arrival"])} | {fmt(x["paired_time_ratio"])}')
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');print(json.dumps([{k:r[k] for k in ['label','totals','violations','ready']} for r in reports],indent=2))
if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='build':build()
    elif sys.argv[1]=='analyze':analyze()
