"""Inference-only data augmentation; existing validation never enters training."""
import json,hashlib,statistics,os
from pathlib import Path
from collections import defaultdict
import numpy as np
from PrepareTeacherCollection import ROOT,model
from AuditTeacherCollection import header
B=ROOT/os.environ.get('MAZE_BOOST_AUDIT','boost36');LABELS=['orbit','oldlate','local','late','rest','h40']
def write(name,obj): (B/name).write_text(json.dumps(obj,indent=2),encoding='utf8')
def jobfile(name,jobs):
    p=ROOT/name
    if p.exists():raise RuntimeError('No evidence overwrite: '+str(p))
    p.write_text(json.dumps(jobs,indent=2))
def discover():
    B.mkdir(exist_ok=True)
    hashes=json.loads((ROOT/'preservation.json').read_text())
    for p in [ROOT/'integration-train.npz',ROOT/'recovery-audit.json',ROOT/'confirmation-audit.json',ROOT/'integration-package.json']:
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    write('preservation.json',hashes)
    entries=[]
    for slot in range(64):
        s=3 if slot%2==0 else 6
        label='oldlate' if s==6 and B.name!='boost36' else 'orbit'
        entries.append(dict(spawn=s,label=label,model=model(label),seed=(5700077 if B.name!='boost36' else 3700011)+slot*100003,mode='native',case='',repeat=0,split='train' if slot<32 else 'development'))
    jobfile(B.name+'-discovery.json',[dict(run=B.name+'/source',expected=64,entries=entries)])
    write('protocol.json',dict(training_steps=0,train_slots=list(range(32)),development_slots=list(range(32,64)),train_cases_per_spawn=8,development_cases_per_spawn=4,gate='Frozen prior gate: fast Goal <=10s OR escape <=10s + no 2s stationary return, then Goal within original 120s; no falls',selection='train only: qualified count, fewer falls, mean post-branch arrival',preserve='old models, old integration package, existing success/recovery demonstrations; append only v2',future_training='20k x3; growth review; 20k x2; no learning now'))
    print('Prepared 64 new source episodes, split before observation')
def candidates():
    if (B/'cases.json').exists():raise RuntimeError('Already selected')
    groups=defaultdict(list)
    paths=list((B/'source').glob('*.json'))+list(B.glob('source-extra-*/*.json'))
    for p in sorted(paths):
        d=json.loads(p.read_text());rr=d['rows'];s=d['spawn'];slot=d['slot'];split=('train' if '-train-' in p.parent.name else 'development') if 'source-extra-' in p.parent.name else ('train' if slot<32 else 'development')
        positions=np.array([r['position'] for r in rr]);t=np.array([r['t'] for r in rr]);v=np.linalg.norm(np.array([r['velocity'] for r in rr])[:,[0,2]],axis=1)
        motion=np.linalg.norm(positions-np.roll(positions,10,axis=0),axis=1)
        valid=(t>6)&(t<min(100,d['seconds']-3))
        if s==3:
            # Target the later inner corner, NOT the earlier escape state from validation.
            region=(np.abs(positions[:,0])<7)&(positions[:,2]<-5)&(positions[:,2]>-8)
            contact=np.array([any(c['name']=='Cube (5)' for c in r['contacts']) for r in rr])
            score=contact*5+(motion<.6)*2+(v<.4)-t*.001
        else:
            region=np.linalg.norm(positions[:,[0,2]]-np.array([16.43,9.34]),axis=1)<(2 if B.name!='boost36' else 4)
            score=(motion<1)*4+(v<.4)*2-t*.002
        ix=np.flatnonzero(valid&region)
        if not len(ix):continue
        i=int(ix[np.argmax(score[ix])]);groups[split,s].append((float(score[i]),p,d,i))
    cases=[]
    for split in ['train','development']:
      for s in [3,6]:
        pool=sorted(groups[split,s],key=lambda x:-x[0]);need=8 if split=='train' else 4
        # Development slots 40+ avoid collision with preserved old confirmation slots32..39.
        if split=='development':pool=[x for x in pool if not 32<=x[2]['slot']<40]
        unique=[];used=set()
        for x in pool:
            if x[2]['slot'] not in used:unique.append(x);used.add(x[2]['slot'])
        pool=unique
        if len(pool)<(4 if split=='train' else 2):raise RuntimeError(f'Insufficient new {split} S{s}: {len(pool)}')
        for score,p,d,i in pool[:need]:
            rr=d['rows'];cid=f'B36-{split}-S{s}-E{d["slot"]}';cp=B/'cases'/f'{cid}.json';cp.parent.mkdir(exist_ok=True)
            case=dict(case_id=cid,spawn=s,seed=d['seed'],slot=d['slot'],center=[rr[i]['position'][0],rr[i]['position'][2]],branch_decision=i,branch_seconds=rr[i]['t'],snapshot=rr[i],prefix=rr[:i],source_label=d['label'],noise=d['mode'],reachable_from_spawn=True)
            cp.write_text(json.dumps(case,separators=(',',':')))
            cases.append(dict(case_id=cid,path=str(cp),source_path=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),spawn=s,slot=d['slot'],seed=d['seed'],split=split,branch=i,branch_seconds=rr[i]['t'],position=rr[i]['position'],source_outcome=d['outcome'],mode='native'))
    write('cases.json',cases);jobs=[]
    for label in LABELS:
        entries=[dict(skip=True) for _ in range(64)]
        for c in cases:
            if c['split']!='train':continue
            entries[c['slot']]=dict(skip=False,spawn=c['spawn'],label=label,model=model(label),seed=c['seed'],mode='native',case=c['path'],repeat=0)
        jobs.append(dict(run=B.name+'/train-'+label,expected=sum(c['split']=='train' for c in cases),entries=entries))
    jobfile(B.name+'-teachers.json',jobs);print('Selected',len(cases),'cases;',sum(c['split']=='train' for c in cases),'TRAIN x6 teachers;',sum(c['split']=='development' for c in cases),'development deferred')
def extra():
    jobs=[]
    for round in range(6):
        split='train' if round<4 else 'development';entries=[dict(skip=True) for _ in range(64)]
        for slot in range(1,64,2):entries[slot]=dict(skip=False,spawn=6,label='oldlate',model=model('oldlate'),seed=17700031+round*10000019+slot*100003,mode='native',case='',repeat=0)
        jobs.append(dict(run=B.name+f'/source-extra-{split}-{round}',expected=32,entries=entries))
    jobfile(B.name+'-extra.json',jobs)
    write('supplemental-source-protocol.json',dict(training_steps=0,jobs=jobs,purpose='Rare original wandering region within2m; source OldLate, new seeds only; rounds0-3TRAIN,4-5development'))
    print('192 new S6 discovery episodes,128TRAIN+64development')
def evaluate(c,p):
    d=json.loads(p.read_text());rr=[r for r in d['rows'] if r['phase']=='model_recovery'];source=json.loads(Path(c['source_path']).read_text());ex=source['rows'][c['branch']:];n=min(len(rr),len(ex))
    same=n>0 and all(a['decision']==b['decision'] and a['gaussian']==b['gaussian'] for a,b in zip(rr[:n],ex[:n]))
    full=all([len(o) for o in r['observations']]==[250,242] for r in d['rows'])
    actionok=all(np.max(np.abs(np.clip(np.array(r['mean'])+np.array(r['gaussian'])*r['sigma'],-1,1)-r['action']))<2e-6 for r in rr)
    matched=full and same and actionok and d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
    center=np.array(json.loads(Path(c['path']).read_text())['center']);confirmed=d['branch_seconds']+d['escape_seconds']+2;still=None;restall=False
    for r in rr:
        if r['t']<confirmed:continue
        if np.linalg.norm(np.array(r['position'])[[0,2]]-center)<=1.5 and np.linalg.norm(np.array(r['velocity'])[[0,2]])<.3:
            if still is None:still=r['t']
            if r['t']-still>=2:restall=True
        else:still=None
    elapsed=d['seconds']-d['branch_seconds'];fast=d['outcome']=='Goal' and elapsed<=10
    passed=matched and d['outcome']=='Goal' and (fast or (d['escape_seconds']<=10 and not restall))
    return dict(case_id=c['case_id'],spawn=c['spawn'],split=c['split'],label=d['label'],path=str(p),matched=bool(matched),qualified=bool(passed),outcome=d['outcome'],escape_seconds=d['escape_seconds'],seconds_after_branch=elapsed,restall=restall,pose_error=d['pose_error'],velocity_error=d['velocity_error'],observation_error=d['observation_error']),rr
def select():
    cases=json.loads((B/'cases.json').read_text());results=[];records={};chosen=[]
    for c in cases:
        if c['split']!='train':continue
        for label in LABELS:
            p=next((B/('train-'+label)).glob(c['case_id']+'-R0-'+label+'-*.json'));r,rr=evaluate(c,p);results.append(r);records[c['case_id'],label]=rr
        good=sorted([r for r in results if r['case_id']==c['case_id'] and r['qualified']],key=lambda r:r['seconds_after_branch'])
        if good:chosen.append(good[0])
    ranking={}
    for s in [3,6]:
        options=[]
        for label in LABELS:
            rs=[r for r in results if r['spawn']==s and r['label']==label];qs=[r for r in rs if r['qualified']]
            options.append(dict(label=label,qualified=len(qs),n=len(rs),falls=sum(r['outcome']=='Fall' for r in rs),seconds=statistics.mean(r['seconds_after_branch'] for r in qs) if qs else 999))
        options.sort(key=lambda r:(-r['qualified'],r['falls'],r['seconds']));ranking[str(s)]=options
    write('train-audit.json',dict(training_steps=0,results=results,chosen=chosen,ranking=ranking))
    # Freeze all teacher choices BEFORE running any development or old confirmation cases.
    old=json.loads((ROOT/'recovery-audit.json').read_text())['train_selected_teacher_by_spawn'];selection={s:v['label'] for s,v in old.items()}
    for s in ['3','6']:selection[s]=ranking[s][0]['label']
    validation=[c for c in cases if c['split']=='development']
    for c0 in json.loads((ROOT/'confirmation-case-manifest.json').read_text()):
        case=json.loads(Path(c0['path']).read_text());c=dict(c0,split='prior_confirmation',slot=case['slot'],seed=case['seed'],mode='native');validation.append(c)
    entries=[dict(skip=True) for _ in range(64)]
    for c in validation:
        assert entries[c['slot']]['skip'];label=selection[str(c['spawn'])];c['label']=label
        entries[c['slot']]=dict(skip=False,spawn=c['spawn'],label=label,model=model(label),seed=c['seed'],mode='native',case=c['path'],repeat=0)
    write('validation-manifest.json',validation);write('frozen-teachers.json',selection)
    jobfile(B.name+'-validation.json',[dict(run=B.name+'/validation',expected=len(validation),entries=entries)])
    print('qualified new training cases',len(chosen),'rankings',ranking,'validation cases',len(validation))
def finish():
    val=[]
    validation_manifest=json.loads((B/'validation-manifest.json').read_text())
    for c in validation_manifest:
        p=next((B/'validation').glob(c['case_id']+'-R0-'+c['label']+'-*.json'));r,_=evaluate(c,p);val.append(r)
    train=json.loads((B/'train-audit.json').read_text());old=np.load(ROOT/'integration-train.npz');data={k:old[k].copy() for k in old.files if k!='sample_weight'};extra=defaultdict(list);meta=[];offset=int(old['take'].max())+1
    for j,r in enumerate(train['chosen']):
        c=next(c for c in json.loads((B/'cases.json').read_text()) if c['case_id']==r['case_id']);assert c['split']=='train'
        d=json.loads(Path(r['path']).read_text());rr=[x for x in d['rows'] if x['phase']=='model_recovery'];meta.append(dict(**r,source_path=c['source_path'],take=offset+j))
        for row in rr:
            for k,v in [('rays',row['observations'][0]),('vec',row['observations'][1]),('actions',row['action']),('mean',row['mean']),('gaussian',row['gaussian']),('sigma',row['sigma']),('spawn',r['spawn']),('stage',row['highest_stage']),('source_kind',1),('take',offset+j)]:extra[k].append(v)
    for k in data:data[k]=np.concatenate([data[k],np.asarray(extra[k],dtype=data[k].dtype)])
    training_sources={str(Path(m['source_path']).resolve()).lower() for m in meta}
    validation_sources={str(Path(c['source_path']).resolve()).lower() for c in validation_manifest}
    assert not training_sources&validation_sources
    # Never delete old successes to accommodate a new contradictory label.
    # Quarantine only conflicting new rows; collapse new exact repetitions.
    oldn=len(old['take']);seen={};kept=list(range(oldn));duplicate_new=0;opposed_new=0
    for i in range(len(data['take'])):
        key=hashlib.blake2b(np.round(np.r_[data['rays'][i],data['vec'][i]],5).tobytes(),digest_size=16).digest();a=data['actions'][i]
        prior=seen.get(key)
        if i>=oldn and prior is not None:
            if np.max(np.abs(prior-a))<1e-4:duplicate_new+=1;continue
            den=np.linalg.norm(prior)*np.linalg.norm(a)
            if den>.05**2 and np.dot(prior,a)/den<.5:opposed_new+=1;continue
        if i>=oldn:kept.append(i)
        if key not in seen:seen[key]=a
    data={k:v[kept] for k,v in data.items()}
    # Preserve every original successful behavior row. Only append new TRAIN cases.
    for k in old.files:
        if k!='sample_weight':assert np.array_equal(data[k][:len(old[k])],old[k])
    weights=np.zeros(len(data['take']),float)
    for s in range(1,9):
        mask=data['spawn']==s;nr=len(np.unique(data['take'][mask&(data['source_kind']==1)]));q=.25*min(1,nr/3)
        for kind in [0,1]:
            m=mask&(data['source_kind']==kind);takes=np.unique(data['take'][m]);share=q if kind else 1-q
            for take in takes:
                ix=np.flatnonzero(m&(data['take']==take));weights[ix]=share/(8*len(takes)*len(ix))
    data['sample_weight']=weights;assert np.isclose(weights.sum(),1)
    for s in [1,4]:
        ix=np.flatnonzero(old['spawn']==s);assert np.array_equal(weights[ix],old['sample_weight'][ix])
    assert all(np.isfinite(data[k]).all() for k in ['rays','vec','actions'])
    np.savez_compressed(B/'integration-train-v2.npz',**data)
    hashes=json.loads((B/'preservation.json').read_text());unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    counts={str(s):sum(r['spawn']==s for r in train['chosen']) for s in [3,6]}
    previous=json.loads((ROOT/'confirmation-audit.json').read_text())['results'];controls=[]
    for s in [1,2,4,5,7,8]:
        a=next(r for r in previous if r['spawn']==s);b=next(r for r in val if r['spawn']==s and r['split']=='prior_confirmation')
        controls.append(dict(spawn=s,old_seconds=a['seconds_after_branch'],new_seconds=b['seconds_after_branch'],preserved=b['outcome']=='Goal' and b['seconds_after_branch']<=a['seconds_after_branch']*1.05+.25))
    out=dict(training_steps=0,new_train_recoveries=counts,validation_passed=sum(r['qualified'] for r in val),validation_total=len(val),validation=val,original_models_and_data_unchanged=unchanged,old_rows_preserved=len(old['take']),added_rows=len(data['take'])-len(old['take']),new_duplicates_removed=duplicate_new,new_opposing_rows_quarantined=opposed_new,spawn1_4_rows_and_sampling_weights_unchanged=True,unchanged_start_controls=controls,validation_in_training=False,ready=unchanged and all(n>=4 for n in counts.values()) and all(r['qualified'] for r in val) and all(c['preserved'] for c in controls),new_training_manifest=meta)
    write('readiness.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ['new_training_manifest','validation']}));print([(r['split'],r['spawn'],r['label'],r['outcome'],round(r['escape_seconds'],2),r['qualified']) for r in val])
    (ROOT/'latest-preparation.json').write_text(json.dumps(dict(folder=str(B),readiness=str(B/'readiness.json'),package=str(B/'integration-train-v2.npz'),training_steps=0,ready=out['ready']),indent=2))
if __name__=='__main__':
    import sys
    {'discover':discover,'extra':extra,'cases':candidates,'select':select,'finish':finish}[sys.argv[1]]()
