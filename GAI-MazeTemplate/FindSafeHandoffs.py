"""TRAIN-only empirical handoff search. No weight updates or environment changes."""
import sys
from pathlib import Path
from MazeScopedReplayData import read,save,sha,job,C
R=Path('Diagnostics/SafeHandoffs');OLD=Path('Diagnostics/RecoveryLifecycleV2')
MODEL='Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx'
def create(label,requests):
    es=[dict(skip=True) for _ in range(64)];manifest=[]
    for slot,(m,ix,offset) in enumerate(requests):
        seq=read(m['sequence']);rr=seq['rows'];base=read(m['path']);cid=m['case_id'];assert '-train-' in cid
        cp=R/'cases'/f'{label}-{cid}-{slot}.json';base.update(case_id=f'{cid}-{label}-{slot}',snapshot=rr[ix],prefix=rr[:ix],branch_decision=ix,branch_seconds=rr[ix]['t']);save(cp,base)
        es[slot]=dict(spawn=m['spawn'],seed=base['seed'],model=MODEL,label=label,mode='fixed',case=str(cp),repeat=0,compact=False)
        manifest.append(dict(slot=slot,case_id=cid,spawn=m['spawn'],index=ix,seconds=rr[ix]['t'],offset=offset,source=m,case=str(cp)))
    job('safe-handoff-'+label+'.json',[dict(run='safe-handoffs/'+label,expected=len(requests),entries=es)])
    save(R/(label+'-manifest.json'),manifest);print(label,len(requests))
def prepare():
    R.mkdir(exist_ok=False);save(R/'protocol.json',dict(training_updates=0,environment_changes=False,validation_fit=False,final20_used=False,original_model_sha256=sha(MODEL),offsets=[2,4,6,8],min_teacher_remaining_seconds=3,neighbor_offsets=[-.4,.4]))
    bad={d['case_id'] for d in read(OLD/'verified-handoffs-manifest.json')['rejected']};req=[]
    for m in read(OLD/'handoff-manifest.json'):
        if m['case_id'] not in bad:continue
        rr=read(m['sequence'])['rows']
        for offset in [2,4,6,8]:
            ix=next((i for i,r in enumerate(rr) if r['t']>=m['handoff_seconds']+offset),None)
            if ix is not None and rr[-1]['t']-rr[ix]['t']>=3:req.append((m,ix,offset))
    create('search',req)
def results(label):
    ds={d['slot']:d for p in (C/'safe-handoffs'/label).glob('*.json') for d in [read(p)]};ms=read(R/(label+'-manifest.json'));assert len(ds)==len(ms)
    out=[]
    for m in ms:
        d=ds[m['slot']];assert d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
        out.append(dict(**m,outcome=d['outcome'],total_seconds=d['seconds'],trace=str(next(p for p in (C/'safe-handoffs'/label).glob('*.json') if read(p)['slot']==m['slot']))))
    save(R/(label+'-results.json'),out);return out
def neighbors():
    search=results('search');chosen=[];missing=[]
    good={x['case_id'] for x in read(OLD/'verified-handoffs-manifest.json')['approved']}
    for m in read(OLD/'handoff-manifest.json'):
        seq=read(m['sequence']);rr=seq['rows']
        if m['case_id'] in good:ix=seq['handoff_index']
        else:
            ok=[s for s in search if s['case_id']==m['case_id'] and s['outcome']=='Goal']
            if not ok:missing.append(m['case_id']);continue
            ix=min(ok,key=lambda s:s['index'])['index']
        chosen.append(dict(source=m,index=ix))
    save(R/'selected.json',dict(chosen=chosen,missing=missing))
    req=[]
    for c in chosen:
        m=c['source'];rr=read(m['sequence'])['rows'];t=rr[c['index']]['t']
        for offset in [-.4,.4]:
            ix=next(i for i,r in enumerate(rr) if r['t']>=t+offset);req.append((m,ix,offset))
    create('neighbors',req)
def finish():
    neighbors=results('neighbors');good=[];bad=[]
    for c in read(R/'selected.json')['chosen']:
        cid=c['source']['case_id'];rs=[r for r in neighbors if r['case_id']==cid];assert len(rs)==2
        (good if all(r['outcome']=='Goal' for r in rs) else bad).append(c)
    positives=[];negatives=[]
    for c in good:
        rr=read(c['source']['sequence'])['rows'];positives.append(rr[c['index']]['observations'][1])
        for r in neighbors:
            if r['case_id']==c['source']['case_id']:positives.append(rr[r['index']]['observations'][1])
    for r in read(R/'search-results.json')+neighbors:
        if r['outcome']!='Goal':negatives.append(read(r['source']['sequence'])['rows'][r['index']]['observations'][1])
    for m in read(OLD/'handoff-manifest.json'):
        seq=read(m['sequence'])
        if not seq['handoff_verified']:negatives.append(seq['rows'][seq['handoff_index']]['observations'][1])
    assert positives and all(len(x)==242 for x in positives+negatives)
    save(R/'gate.json',dict(positive=positives,negative=negatives,rms=.03,margin=1.25,source_split='train'))
    save(R/'selection.json',dict(stable=good,unstable=bad,missing=read(R/'selected.json')['missing'],positive_count=len(positives),negative_count=len(negatives),training_updates=0))
    assert sha(MODEL)==read(R/'protocol.json')['original_model_sha256'];print('stable',len(good),'unstable',len(bad),'missing',read(R/'selected.json')['missing'])
if __name__=='__main__':globals()[sys.argv[1]]()
