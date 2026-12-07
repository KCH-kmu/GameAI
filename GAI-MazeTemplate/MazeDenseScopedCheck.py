"""Denser calibration support only; no optimizer, no new validation-derived centers."""
import sys,json
from pathlib import Path
import numpy as np,torch
from MazeScopedCorrection import R,C,STATE,read,save,sha,make_policy,features,policy,export_policy,applied_movement
torch.set_num_threads(2)
def build():
    p=make_policy(torch.load(STATE,weights_only=False)['Policy']);a=np.load(R/'source.npz');xs=[];pred=[]
    for j in range(0,len(a['spawn']),512):
        x,y=features(p,[torch.tensor(a[k][j:j+512]) for k in ['rays','vec']]);xs.append(x);pred.append(y)
    x=torch.cat(xs);pred=torch.cat(pred);z=torch.tanh(x);centers={}
    for label,mask in [('positive',(a['spawn']<=5)&(a['slot']<32)),('negative',(a['spawn']>=6)&(a['slot']<32))]:
        zz=z[mask];_,ix=np.unique(np.round(zz.numpy(),5),axis=0,return_index=True);centers[label]=zz[np.sort(ix)]
    old=torch.load(R/'support.pt',weights_only=False);centers['radius2']=old['radius2'];torch.save(centers,R/'dense-support.pt');q=policy(centers,.05);mu=q.actor.action_model._continuous_distribution.mu;gates=[];errs=[]
    with torch.no_grad():
        for j in range(0,len(x),256):
            xx=x[j:j+256];gate=mu.gate(xx);candidate=mu(xx)/3;base=mu.base(xx)/3;reference=torch.where(torch.tensor(a['spawn'][j:j+256]<=5).unsqueeze(1),pred[j:j+256],base)
            gates.extend(gate.flatten().tolist());errs.extend((applied_movement(candidate)-applied_movement(reference)).norm(dim=1).tolist())
    gate=np.array(gates);err=np.array(errs);rows=[]
    for split,mask in [('calibration',a['slot']<32),('diagnostic',a['slot']>=32)]:
      for s in range(1,9):
        m=mask&(a['spawn']==s);rows.append(dict(split=split,spawn=s,mean_gate=float(gate[m].mean()),full_gate_fraction=float((gate[m]>.99999).mean()),zero_gate_fraction=float((gate[m]<1e-7).mean()),max_action_error=float(err[m].max()),mean_action_error=float(err[m].mean())))
    save(R/'dense-offline.json',dict(optimizer_updates=0,calibration_slots=list(range(32)),positive_centers=len(centers['positive']),negative_centers=len(centers['negative']),margin=.05,radius2=float(centers['radius2']),selection='All calibration feature vectors deduplicated at5decimal, same radius and wide margin; no heldout features added',rows=rows))
    export_policy(q,'Assets/AIG-Works/MazeProject/Models/MazeScoped_dense')
    entries=[dict(spawn=i%8+1,label='dense',model='Assets/AIG-Works/MazeProject/Models/MazeScoped_dense.onnx',seed=101+i*100000,mode='fixed',case='',repeat=0,compact=True) for i in range(64)]
    save(C/'scoped-dense-evaluate.json',[dict(run='scoped/eval-dense',expected=64,entries=entries)]);print('Dense centers',len(centers['positive']),len(centers['negative']))
def analyze():
    from AnalyzeIntegratedGrowth import metrics
    base=[read(p) for p in (C/'movement-loss-ab/baseline-r0').glob('*.json')];corrected=[read(p) for p in (C/'movement-loss-ab/after-r3').glob('*.json')];refs={d['slot']:d for d in base if d['spawn']>=6};refs.update({d['slot']:d for d in corrected if d['spawn']<=5})
    import statistics
    files=list((C/'scoped/eval-dense').glob('*.json'));assert len(files)==64;ds=[read(p) for p in files];rows=[];violations=[]
    for d in ds:
        b=refs[d['slot']];assert d['seed']==b['seed'] and d['rows'][0]['observations']==b['rows'][0]['observations'];assert all(max(abs(z) for z in r['sigma'])==0 for r in d['rows'])
    for s in range(1,9):
        sub=[d for d in ds if d['spawn']==s];a,b=metrics([d for d in refs.values() if d['spawn']==s]),metrics(sub);common=[d for d in sub if d['outcome']=='Goal' and refs[d['slot']]['outcome']=='Goal'];ratio=statistics.mean(d['seconds'] for d in common)/statistics.mean(refs[d['slot']]['seconds'] for d in common) if common else None
        ok=b['goals']>=a['goals'] and b['falls']<=a['falls'] and len(common)==a['goals'];time_ok=ratio is not None and ratio<=1.01
        if not ok or (s<=5 or s==6) and not time_ok:violations.append(s)
        rows.append(dict(spawn=s,reference=a,candidate=b,common_successes=len(common),paired_time_ratio=ratio,success_preserved=ok,time_preserved=time_ok))
    report=dict(label='dense',totals=metrics(ds),per_start=rows,violations=violations,ready=not violations,optimizer_steps=0,deployed=False);save(R/'dense-evaluation.json',report)
    protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items());summary=read(R/'summary.json');summary['candidates'].append(report);summary['ready_candidates']=[r['label'] for r in summary['candidates'] if r['ready']];save(R/'summary.json',summary)
    lines=['','dense: 같은 calibration자료를 더 촘촘하게 반영. 가중치학습0. 검증자료 중심 추가0.',f'성공 {report["totals"]["goals"]}/64, 추락 {report["totals"]["falls"]}, 준비={report["ready"]}','시작점 | 기준/후보 성공 | 기준/후보 보정시간 | 공동성공 시간비']
    fmt=lambda v:'-' if v is None else f'{v:.3f}'
    for x in rows:
        a,b=x['reference'],x['candidate'];lines.append(f'{x["spawn"]} | {a["goals"]}/{b["goals"]} | {fmt(a["normalized_arrival"])}/{fmt(b["normalized_arrival"])} | {fmt(x["paired_time_ratio"])}')
    with (R/'report-ko.txt').open('a',encoding='utf8') as f:f.write('\n'.join(lines))
    print(json.dumps({k:report[k] for k in ['totals','violations','ready']},indent=2))
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='analyze':analyze()
