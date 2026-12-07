"""Resolve proposed teacher labels using matched physics; no fitting."""
import json,statistics,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from PrepareTeacherCollection import ROOT
from PrepareTeacherRecovery import LABELS
def audit():
    cases=json.loads((ROOT/'recovery-case-manifest.json').read_text());results=[];recordings={};noise={};issues=[]
    for c in cases:
      for label in LABELS:
        files=list((ROOT/('recovery-'+label)).glob(c['case_id']+'-R0-'+label+'-*.json'))
        if len(files)!=1:raise RuntimeError(f'Missing case {c["case_id"]} {label}')
        path=files[0];d=json.loads(path.read_text());rr=d['rows'];branch=[r for r in rr if r['phase']=='model_recovery']
        complete=bool(branch) and all(len(r['observations'])==2 and [len(o) for o in r['observations']]==[250,242] for r in rr)
        actions_valid=True
        for row in branch:
            expected=np.clip(np.array(row['mean'])+np.array(row['gaussian'])*np.array(row['sigma']),-1,1)
            if not np.isfinite(np.array(row['observations'][0]+row['observations'][1])).all() or np.max(np.abs(expected-row['action']))>2e-6:actions_valid=False;break
        matched=complete and actions_valid and not d['teacher'] and d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
        # Branch is action-decision aligned; same seed alone is not enough.
        seq=np.array([r['gaussian'] for r in branch],np.float32)
        if c['case_id'] in noise:
            prior=noise[c['case_id']];n=min(len(prior),len(seq));same=n>0 and np.array_equal(prior[:n],seq[:n])
        else:noise[c['case_id']]=seq;same=True
        matched &= same
        # Goal is terminal success, including arrival before the 2s dwell finishes.
        # Raw `reentries` includes transient crossings BEFORE confirmed escape.
        # Reject actual renewed stagnation, not harmless movement across a radius.
        center=np.array(json.loads(Path(c['path']).read_text())['center'])
        confirmed=d['branch_seconds']+d['escape_seconds']+2
        still_since=None;returned_stall=False
        for row in branch:
            if row['t']<confirmed:continue
            inside=np.linalg.norm(np.array(row['position'])[[0,2]]-center)<=1.5
            slow=np.linalg.norm(np.array(row['velocity'])[[0,2]])<.3
            if inside and slow:
                if still_since is None:still_since=row['t']
                if row['t']-still_since>=2:returned_stall=True
            else:still_since=None
        fast_goal=d['outcome']=='Goal' and d['seconds']-d['branch_seconds']<=10
        escape=fast_goal or (d['escape_seconds']<=10 and not returned_stall)
        qualified=matched and escape and d['outcome']=='Goal'
        r=dict(case_id=c['case_id'],split=c['split'],spawn=c['spawn'],label=label,path=str(path),outcome=d['outcome'],escape_seconds=d['escape_seconds'],reentries=d['reentries'],fast_goal=bool(fast_goal),returned_stall=returned_stall,seconds_after_branch=d['seconds']-d['branch_seconds'],pose_error=d['pose_error'],velocity_error=d['velocity_error'],observation_error=d['observation_error'],same_noise=same,full_observations=complete,matched=bool(matched),qualified=bool(qualified))
        results.append(r);recordings[c['case_id'],label]=(d,path)
        if not matched:issues.append(r)
    selection={}
    for s in range(1,9):
        options=[]
        for label in LABELS:
            group=[r for r in results if r['spawn']==s and r['split']=='train' and r['label']==label];q=[r for r in group if r['qualified']]
            options.append(dict(label=label,n=len(group),qualified=len(q),falls=sum(r['outcome']=='Fall' for r in group),time=statistics.mean(r['seconds_after_branch'] for r in q) if q else 999))
        options.sort(key=lambda o:(-o['qualified'],o['falls'],o['time']));selection[str(s)]=options[0]
    decisions=[];arrays=defaultdict(list);manifest=[]
    for c in cases:
        group=[r for r in results if r['case_id']==c['case_id']];qualified=sorted([r for r in group if r['qualified']],key=lambda r:(r['seconds_after_branch'],r['escape_seconds']))
        # Development never chooses a new target; tests the frozen train-selected teacher.
        chosen=qualified[0] if c['split']=='train' and qualified else next((r for r in group if r['label']==selection[str(c['spawn'])]['label']),None)
        eligible=c['split']=='train' and chosen is not None and chosen['qualified']
        decisions.append(dict(case_id=c['case_id'],split=c['split'],spawn=c['spawn'],max_angle=c['max_angle'],source_stuck=c['stuck'],source_outcome=c['source_outcome'],chosen=chosen,qualified_teachers=[r['label'] for r in qualified],train_eligible=bool(eligible),unresolved=not bool(qualified)))
        if eligible:
            d,path=recordings[c['case_id'],chosen['label']];rows=[r for r in d['rows'] if r['phase']=='model_recovery'];take=len(manifest)
            manifest.append(dict(case_id=c['case_id'],source_path=c['source_path'],path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),teacher=chosen['label'],spawn=c['spawn'],rows=len(rows),split='train'))
            for row in rows:
                for k,v in [('rays',row['observations'][0]),('vec',row['observations'][1]),('actions',row['action']),('mean',row['mean']),('gaussian',row['gaussian']),('sigma',row['sigma']),('spawn',c['spawn']),('take',take),('stage',row['highest_stage'])]:arrays[k].append(v)
    if arrays:np.savez_compressed(ROOT/'train-recovery-candidates.npz',**{k:np.asarray(v,dtype=np.int32 if k in ['spawn','take','stage'] else np.float32) for k,v in arrays.items()})
    dev=[d for d in decisions if d['split']=='development']
    report=dict(training_steps=0,reconstruction_tolerances={'position':.01,'velocity':.01,'max_observation':.02,'noise':'bitwise identical at matching decisions'},escape_gate='Goal within 10 seconds OR leave 1.5m radius within 10 seconds, remain outside >=2s and no subsequent >=2s stationary return; additionally Goal before original timeout, no fall',gate_correction='Original zero-reentry/dwell gate falsely rejected fast Goal and pre-escape boundary oscillation. Same corrected rule applied to every train/development candidate; failed full episodes still excluded.',cases=len(cases),rollouts=len(results),issues=issues,train_selected_teacher_by_spawn=selection,development_passed=sum(d['chosen'] is not None and d['chosen']['qualified'] for d in dev),development_cases=len(dev),results=results,decisions=decisions,training_manifest=manifest,teacher_conflict_warning='Winner chosen per TRAIN state; no action averaging. A different successful path is not inherently invalid. Development outcomes cannot be used to replace the frozen train-selected teacher.')
    (ROOT/'recovery-audit.json').write_text(json.dumps(report,indent=2));print('matched errors',len(issues),'eligible training recoveries',len(manifest),'development',report['development_passed'],'/',len(dev))
    for c in decisions:
        print(c['case_id'],c['chosen']['label'] if c['chosen'] else '-',c['chosen']['qualified'] if c['chosen'] else False,'alternatives',c['qualified_teachers'])
if __name__=='__main__':audit()
