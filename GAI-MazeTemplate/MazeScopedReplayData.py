"""Collect normal and reachable off-path recovery data, split before collection."""
import json,hashlib,shutil,sys,statistics
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
R=Path('Diagnostics/ScopedReplay');C=Path('Diagnostics/TeacherCollection');M='Assets/AIG-Works/MazeProject/Models/MazeScoped_dense.onnx'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).parent.mkdir(exist_ok=True,parents=True);Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def entries(model,label,seed,compact=False):return [dict(spawn=i%8+1,label=label,model=model,seed=seed+i*100003,mode='fixed',case='',repeat=0,compact=compact) for i in range(64)]
def job(name,jobs):
    path=C/name;assert not path.exists();save(path,jobs)
def prepare():
    R.mkdir(exist_ok=False);(R/'preserved').mkdir()
    files=[M,'Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx','Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity','Diagnostics/ScopedCorrection/dense-support.pt','Diagnostics/MovementLossAB/after/round3.pt','MazeAppliedMovementLoss.py','MazeScopedCorrection.py']
    hashes={p:sha(p) for p in files}
    for p in files:shutil.copy2(p,R/'preserved'/Path(p).name)
    save(R/'protocol.json',dict(hashes=hashes,normal_train_seed=170000001,normal_validation_seed=180000001,recovery_train_slots=list(range(48)),recovery_validation_slots=list(range(48,64)),steps_per_round=20000,rounds=3,noise=0,final20_used=False,validation_in_training=False,gate_frozen=True,base_frozen=True,automatic_deployment=False,perturbation='Last4 prefix actions blend65% original35% perpendicular, deterministic alternating side. Excluded from imitation labels.'))
    job('scoped-replay-normal.json',[dict(run='scoped-replay/normal-train',expected=64,entries=entries(M,'current',170000001)),dict(run='scoped-replay/normal-validation',expected=64,entries=entries(M,'current',180000001))]);print('Preserved candidate; queued128 normal episodes')
def perturb():
    allfiles=list((C/'scoped-replay/normal-train').glob('*.json'))+list((C/'scoped-replay/normal-validation').glob('*.json'));assert len(allfiles)==128
    ds={(('train' if p.parent.name.endswith('train') else 'validation'),read(p)['slot']):(p,read(p)) for p in allfiles};ee=[];manifest=[]
    for slot in range(64):
        split='train' if slot<48 else 'validation';path,d=ds[split,slot];assert d['outcome']=='Goal'
        rr=d['rows'];tgt=4.+(slot//8)*1.2;ix=next(i for i,r in enumerate(rr) if r['t']>=tgt);ix=min(ix,len(rr)-20);assert ix>6
        prefix=json.loads(json.dumps(rr[:ix]));sign=1 if (slot//8)%2==0 else -1
        for row in prefix[-4:]:
            a=np.array(row['action']);perp=np.array([-a[1],a[0]])*sign;row['action']=(.65*a+.35*perp).tolist()
        cid=f'SR-{split}-S{d["spawn"]}-E{slot}';cp=R/'perturb-cases'/f'{cid}.json'
        save(cp,dict(case_id=cid,spawn=d['spawn'],seed=d['seed'],slot=slot,center=[rr[ix]['position'][0],rr[ix]['position'][2]],branch_decision=ix,branch_seconds=rr[ix]['t'],snapshot=rr[ix],prefix=prefix,source_label='current',noise='fixed',note='Intentional state perturbation; snapshot placeholder, not a matched validation case.'))
        ee.append(dict(spawn=d['spawn'],label='perturbed-current',model=M,seed=d['seed'],mode='fixed',case=str(cp),repeat=0,compact=False));manifest.append(dict(case_id=cid,split=split,spawn=d['spawn'],slot=slot,source=str(path),perturb_case=str(cp)))
    save(R/'split-manifest.json',manifest);job('scoped-replay-perturb.json',[dict(run='scoped-replay/perturbed-source',expected=64,entries=ee)]);print('Prepared64 deterministic perturbed prefixes;48train/16validation')
def cases():
    files=list((C/'scoped-replay/perturbed-source').glob('*.json'));assert len(files)==64;ds={read(p)['slot']:(p,read(p)) for p in files};cases=[]
    for info in read(R/'split-manifest.json'):
        path,d=ds[info['slot']];rr=d['rows'];ix=next((i for i,r in enumerate(rr) if r['phase']=='model_recovery'),None)
        if ix is None:continue
        snap=rr[ix];cid=info['case_id'];cp=R/'cases'/f'{cid}.json'
        save(cp,dict(case_id=cid,spawn=d['spawn'],seed=d['seed'],slot=d['slot'],center=[snap['position'][0],snap['position'][2]],branch_decision=ix,branch_seconds=snap['t'],snapshot=snap,prefix=rr[:ix],source_label='perturbed-current',noise='fixed',reachable_from_spawn=True))
        cases.append(dict(**info,path=str(cp),source_path=str(path),source_sha256=sha(path),branch=ix,branch_seconds=snap['t'],seed=d['seed']))
    assert len(cases)==64;save(R/'cases.json',cases)
    from PrepareTeacherCollection import model
    jobs=[]
    for label in ['current','h40','oldlate','base']:
        ee=[dict(skip=True) for _ in range(64)]
        for c in cases:
            if label!='current' and c['split']!='train':continue
            asset=M if label=='current' else ('Assets/AIG-Works/MazeProject/Models/MazeMovementAB_baseline.onnx' if label=='base' else model(label))
            ee[c['slot']]=dict(spawn=c['spawn'],label=label,model=asset,seed=c['seed'],mode='fixed',case=c['path'],repeat=0,compact=False)
        jobs.append(dict(run=f'scoped-replay/recovery-{label}',expected=sum(not e.get('skip',False) for e in ee),entries=ee))
    job('scoped-replay-teachers.json',jobs);print('Prepared matched recovery:64 current +48x3 teacher training only')
def package():
    import torch
    from MazeScopedCorrection import policy,features
    torch.set_num_threads(2);p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05);mu=p.actor.action_model._continuous_distribution.mu
    cases=read(R/'cases.json');rows=[];data=defaultdict(list);manifest=[];teacher_stats=[];selected=[]
    def append(path,d,rr,kind):
        take=len(manifest);manifest.append(dict(path=str(path),sha256=sha(path),spawn=d['spawn'],kind=kind,split='train',take=take))
        for r in rr:
            assert [len(o) for o in r['observations']]==[250,242] and max(abs(v) for v in r['sigma'])==0
            for k,v in [('rays',r['observations'][0]),('vec',r['observations'][1]),('action',r['action']),('spawn',d['spawn']),('take',take),('kind',kind)]:data[k].append(v)
    for path in sorted((C/'scoped-replay/normal-train').glob('*.json')):
        d=read(path);assert d['outcome']=='Goal';append(path,d,d['rows'][2:],0)
    for c in cases:
        options=[]
        for label in ['current','h40','oldlate','base']:
            if c['split']!='train' and label!='current':continue
            matches=list((C/f'scoped-replay/recovery-{label}').glob(c['case_id']+'-*.json'));assert len(matches)==1;path=matches[0];d=read(path)
            matched=d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
            elapsed=d['seconds']-d['branch_seconds'];qualified=matched and d['outcome']=='Goal' and (d['escape_seconds']<=10 or elapsed<=10)
            st=dict(case_id=c['case_id'],split=c['split'],spawn=c['spawn'],label=label,path=str(path),outcome=d['outcome'],matched=matched,qualified=qualified,seconds_after_branch=elapsed);teacher_stats.append(st)
            if c['split']=='train' and qualified:options.append((elapsed,label,path,d,st))
        if c['split']=='train' and options:
            _,label,path,d,st=min(options,key=lambda x:x[0]);selected.append(st);append(path,d,[r for r in d['rows'] if r['phase']=='model_recovery'],1)
    assert len(selected)>=16,'Insufficient qualified recovery training data'
    a={k:np.asarray(v,dtype=np.int32 if k in ['spawn','take','kind'] else np.float32) for k,v in data.items()};xs=[];bases=[];gates=[]
    for j in range(0,len(a['spawn']),256):
        x,_=features(p,[torch.tensor(a[k][j:j+256]) for k in ['rays','vec']])
        with torch.no_grad():xs.append(x.numpy());bases.append((mu.base(x)/3).numpy());gates.append(mu.gate(x).numpy())
    a['features']=np.concatenate(xs);a['base']=np.concatenate(bases);a['gate']=np.concatenate(gates)
    # The gate is frozen; zero-gate recovery rows cannot update this residual.
    trainable=(a['kind']==0)|(a['gate'][:,0]>.05);excluded=int((~trainable).sum());a={k:v[trainable] for k,v in a.items()}
    w=np.zeros(len(a['spawn']));shares={}
    for s in range(1,9):
        mask=a['spawn']==s;repair=np.any(mask&(a['kind']==1));shares[s]=.1 if repair else 0
        for kind in np.unique(a['kind'][mask]):
            takes=np.unique(a['take'][mask&(a['kind']==kind)]);share=shares[s] if kind else 1-shares[s]
            for t in takes:
                ix=np.flatnonzero(mask&(a['kind']==kind)&(a['take']==t));w[ix]=share/8/len(takes)/len(ix)
    assert np.isclose(w.sum(),1);a['weight']=w;np.savez_compressed(R/'train.npz',**a)
    normal=[read(path) for path in (C/'scoped-replay/normal-validation').glob('*.json')];assert len(normal)==64
    six=[d['seconds'] for d in normal if d['spawn']==6 and d['outcome']=='Goal'];reference=read('Diagnostics/ScopedCorrection/confirmation.json');ref6=reference['per_start'][5]['confirmation']['seconds'];guard=all(d['outcome']=='Goal' for d in normal) and len(six)==8 and statistics.mean(six)<=ref6*1.01
    report=dict(training_rows=len(w),normal_rows=int((a['kind']==0).sum()),recovery_rows=int((a['kind']==1).sum()),recovery_episodes=len(selected),selected=selected,manifest=manifest,teacher_stats=teacher_stats,zero_gate_recovery_rows_excluded=excluded,train_probability_recovery_per_spawn=shares,validation_in_training=False,training_npz_sha256=sha(R/'train.npz'),preservation_passed=guard,normal_validation_goals=sum(d['outcome']=='Goal' for d in normal),six_reference_seconds=ref6,six_current_seconds=statistics.mean(six) if six else None,old_final20_used=False)
    save(R/'data-audit.json',report);save(R/'pretrain-gate.json',dict(allow_training=guard,reason='64/64 fixed full-start and S6 <=1% reference, train/validation separated',optimizer_updates=0));print({k:v for k,v in report.items() if k not in ['selected','manifest','teacher_stats']})
if __name__=='__main__':globals()[sys.argv[1]]()
