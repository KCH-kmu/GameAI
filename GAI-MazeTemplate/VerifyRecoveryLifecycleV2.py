"""No optimizer: compare runtime changes, prepare TRAIN-only handoff trajectories."""
import json,sys,statistics
from pathlib import Path
import torch
from torch import nn
from TrainRecoveryLifecycle import build
from MazeScopedReplayData import read,save,sha,entries,job,C
from MazeScopedCorrection import export_policy
from AnalyzeIntegratedGrowth import metrics
R=Path('Diagnostics/RecoveryLifecycleV2')
torch.set_num_threads(2)

class RecoverySupportMean(nn.Module):
    def __init__(self,old):
        super().__init__();self.old=old;self.in_features=old.in_features;self.out_features=2
    def forward(self,x):
        state=x[:,:-1];f=self.old.full
        # Only inside recovery mode: use TRAIN support, not normal-state protection.
        # Larger support is explicitly experimental; zero outside RMS .1.
        dr=f.accepted.distances(torch.tanh(state),f.repair)
        support=torch.clamp(1-dr/.01,0,1)
        return f.accepted(state)+3*x[:,-1:].clamp(0,1)*support*f.recovery_head(torch.tanh(state))

def prepare():
    p=build();p.actor.load_state_dict(torch.load('Diagnostics/RecoveryLifecycle/r5/checkpoint.pt',weights_only=False)['Policy'])
    paths=['Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx','Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity']
    save(R/'protocol.json',dict(training_updates=0,environment_changed=False,final20_used=False,validation_fit=False,baseline='lifecycle/r5',hashes={x:sha(x) for x in paths},support_rms=.1,variants=['rules','support']))
    jobs=[]
    for variant in ['rules','support']:
        if variant=='support':p.actor.action_model._continuous_distribution.mu=RecoverySupportMean(p.actor.action_model._continuous_distribution.mu)
        model=f'Assets/AIG-Works/MazeProject/Models/MazeLifecycleV2_{variant}'
        export_policy(p,model)
        normal=entries(model+'.onnx',variant,180000001,True);rec=[dict(skip=True) for _ in range(64)]
        for c in read('Diagnostics/ScopedReplay/cases.json'):
            if c['split']=='validation':rec[c['slot']]=dict(spawn=c['spawn'],seed=c['seed'],model=model+'.onnx',label=variant,mode='fixed',case=c['path'],repeat=0,compact=True)
        for group,es,n in [('normal',normal,64),('recovery',rec,16)]:
            for e in es:
                if not e.get('skip'):e.update(recovery_lifecycle=True,progress_window=True)
            jobs.append(dict(run=f'lifecycle-v2/{variant}-{group}',expected=n,entries=es))
    if (C/'lifecycle-v2-eval.json').exists():assert read(C/'lifecycle-v2-eval.json')==jobs
    else:job('lifecycle-v2-eval.json',jobs)
    handoff=[];manifest=[]
    cases={c['case_id']:c for c in read('Diagnostics/ScopedReplay/cases.json') if c['split']=='train'}
    for m in read('Diagnostics/HumanRecoveryDataset/manifest.json'):
        if m['role']!='repair-teacher17' or m['source']!='teacher':continue
        d=read(m['path']);cid=m['case_id'];assert cid in cases and d['outcome']=='Goal'
        rr=d['rows'];modelrows=[(i,r) for i,r in enumerate(rr) if r['phase']=='model_recovery'];start=modelrows[0][1]
        # A demonstrator must progress >2m, then sustain a further2s before handoff.
        import numpy as np
        escaped=next((i for i,r in modelrows if np.linalg.norm(np.array(r['position'])[[0,2]]-np.array(start['position'])[[0,2]])>=2),None)
        if escaped is None:continue
        ix=next((i for i in range(escaped+1,len(rr)) if rr[i]['t']>=rr[escaped]['t']+2),None)
        if ix is None or ix>=len(rr)-5:continue
        cp=R/'handoff-cases'/f'{cid}.json';base=read(cases[cid]['path']);base.update(snapshot=rr[ix],prefix=rr[:ix],branch_decision=ix,branch_seconds=rr[ix]['t'])
        save(cp,base)
        # Actual full observations/actions, never interpolated or averaged labels.
        save(R/'sequences'/f'{cid}.json',dict(split='train',case_id=cid,source=m['path'],source_sha256=sha(m['path']),rows=rr,escape_index=escaped,handoff_index=ix,global_goal_success=True,handoff_verified=False))
        handoff.append(dict(spawn=d['spawn'],seed=d['seed'],model=paths[0],label='handoff',mode='fixed',case=str(cp),repeat=0,compact=False))
        manifest.append(dict(case_id=cid,spawn=d['spawn'],path=str(cp),sequence=str(R/'sequences'/f'{cid}.json'),source=m['path'],handoff_seconds=rr[ix]['t']))
    assert len({m['case_id'] for m in manifest})==len(manifest)
    ee=[dict(skip=True) for _ in range(64)]
    for i,e in enumerate(handoff):ee[i]=e
    assert handoff
    job('lifecycle-v2-handoff.json',[dict(run='lifecycle-v2/handoff-train',expected=len(handoff),entries=ee)])
    save(R/'handoff-manifest.json',manifest);print('Prepared2x80 paired checks and',len(handoff),'TRAIN handoffs; no training')

def analyze():
    report={}
    for variant in ['rules','support']:
        report[variant]={};viol=[]
        for group,n in [('normal',64),('recovery',16)]:
            ds=[read(p) for p in (C/f'lifecycle-v2/{variant}-{group}').glob('*.json')];assert len(ds)==n
            bs={d['slot']:d for d in (read(p) for p in (C/f'lifecycle/r5-{group}').glob('*.json'))};rows=[]
            for s in range(1,9):
                sub=[d for d in ds if d['spawn']==s];old=[bs[d['slot']] for d in sub]
                lost=sum(b['outcome']=='Goal' and a['outcome']!='Goal' for a,b in zip(sub,old));falls=sum(a['outcome']=='Fall' and b['outcome']!='Fall' for a,b in zip(sub,old));ratio=metrics(sub)['seconds']/metrics(old)['seconds'] if metrics(sub)['seconds'] and metrics(old)['seconds'] else None
                if lost or falls or (group=='normal' and (ratio is None or ratio>1.01)):viol.append(dict(group=group,spawn=s,lost=lost,newfalls=falls,time_ratio=ratio))
                rows.append(dict(spawn=s,before=metrics(old),after=metrics(sub),time_ratio=ratio))
            for d in ds:
                assert all(max(map(abs,r['sigma']))==0 for r in d['rows'])
                if group=='recovery':assert d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
            report[variant][group]=dict(metrics=metrics(ds),per_start=rows,loop_episodes=sum(any(r.get('recovery_trigger')=='Loop' for r in d['rows']) for d in ds),safety_timeout_episodes=sum(any(r.get('recovery_release_reason')=='SafetyTimeout' for r in d['rows']) for d in ds))
        report[variant]['violations']=viol;report[variant]['preserved']=not viol
    hand=[read(p) for p in (C/'lifecycle-v2/handoff-train').glob('*.json')];manifest=read(R/'handoff-manifest.json');assert len(hand)==len(manifest)
    for d in hand:assert d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
    report['handoff']=dict(metrics=metrics(hand),cases=[dict(case_id=d['case_id'],spawn=d['spawn'],outcome=d['outcome'],seconds=d['seconds']) for d in hand])
    for d,m in zip(sorted(hand,key=lambda d:d['slot']),manifest):
        seq=read(m['sequence']);seq['handoff_verified']=d['outcome']=='Goal';seq['handoff_outcome']=d['outcome'];save(m['sequence'],seq)
    for path,h in read(R/'protocol.json')['hashes'].items():assert sha(path)==h
    save(R/'evaluation.json',report)
    print(json.dumps({v:dict(normal=report[v]['normal']['metrics'],recovery=report[v]['recovery']['metrics'],preserved=report[v]['preserved'],violations=report[v]['violations']) for v in ['rules','support']},indent=2));print('handoff',report['handoff']['metrics'])

if __name__=='__main__':globals()[sys.argv[1]]()
