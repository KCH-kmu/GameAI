"""Confirm the frozen teacher choices/gate on eight unused development branches."""
import json,hashlib
from pathlib import Path
import numpy as np
from PrepareTeacherCollection import ROOT,model
from AuditTeacherCollection import header
def prepare():
    if (ROOT/'confirmation-jobs.json').exists():raise RuntimeError('Do not overwrite')
    selection=json.loads((ROOT/'recovery-audit.json').read_text())['train_selected_teacher_by_spawn']
    cases=[];entries=[dict(skip=True) for _ in range(64)]
    prior={str(Path(c['source_path']).resolve()).lower() for c in json.loads((ROOT/'recovery-case-manifest.json').read_text())}
    for slot in range(32,40):
        path=next(p for p in (ROOT/'development-native-2').glob('*.json') if header(p)['slot']==slot)
        assert str(path.resolve()).lower() not in prior
        d=json.loads(path.read_text());rows=d['rows'];s=d['spawn']
        pos=np.array([r['position'] for r in rows]);v=np.linalg.norm(np.array([r['velocity'] for r in rows])[:,[0,2]],axis=1)
        displacement=np.linalg.norm(pos-np.roll(pos,10,axis=0),axis=1)
        valid=np.array([r['t']>6 and r['t']<min(d['seconds']-3,90) and np.linalg.norm(r['observations'][1][:2])*60>5 for r in rows])
        stalled=valid&(v<.3)&(displacement<.35)
        contact=valid&np.array([len(r['contacts'])>0 for r in rows])
        pool=np.flatnonzero(stalled if stalled.any() else contact if contact.any() else valid);assert len(pool)
        index=int(pool[0]);case_id=f'TC-confirm-S{s}-E{slot}';cp=ROOT/'confirmation-cases'/f'{case_id}.json';cp.parent.mkdir(exist_ok=True)
        case=dict(case_id=case_id,spawn=s,seed=d['seed'],slot=slot,center=pos[index,[0,2]].tolist(),branch_decision=index,branch_seconds=rows[index]['t'],snapshot=rows[index],prefix=rows[:index],source_label=d['label'],noise=d['mode'],reachable_from_spawn=True)
        cp.write_text(json.dumps(case,separators=(',',':')));label=selection[str(s)]['label']
        cases.append(dict(case_id=case_id,spawn=s,source_path=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),path=str(cp),label=label,branch=index,stalled=bool(stalled[index])))
        entries[slot]=dict(skip=False,spawn=s,label=label,model=model(label),seed=d['seed'],mode='native',case=str(cp),repeat=0)
    (ROOT/'confirmation-case-manifest.json').write_text(json.dumps(cases,indent=2));(ROOT/'confirmation-jobs.json').write_text(json.dumps([dict(run='confirmation',split='confirmation',expected=8,entries=entries)],indent=2));print('Frozen 8 confirmation cases, unused source episodes, excluded from all training')
def audit():
    cases=json.loads((ROOT/'confirmation-case-manifest.json').read_text());results=[]
    for c in cases:
        path=next((ROOT/'confirmation').glob(c['case_id']+'-R0-'+c['label']+'-*.json'));d=json.loads(path.read_text());branch=[r for r in d['rows'] if r['phase']=='model_recovery'];source=json.loads(Path(c['source_path']).read_text());expected=source['rows'][c['branch']:];n=min(len(expected),len(branch))
        same_noise=n>0 and all(a['decision']==b['decision'] and a['gaussian']==b['gaussian'] for a,b in zip(branch[:n],expected[:n]))
        complete=all([len(o) for o in r['observations']]==[250,242] for r in d['rows'])
        matched=complete and same_noise and d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
        center=np.array(json.loads(Path(c['path']).read_text())['center']);confirmed=d['branch_seconds']+d['escape_seconds']+2;still=None;restall=False
        for row in branch:
            if row['t']<confirmed:continue
            if np.linalg.norm(np.array(row['position'])[[0,2]]-center)<=1.5 and np.linalg.norm(np.array(row['velocity'])[[0,2]])<.3:
                if still is None:still=row['t']
                if row['t']-still>=2:restall=True
            else:still=None
        fast=d['outcome']=='Goal' and d['seconds']-d['branch_seconds']<=10
        qualified=matched and d['outcome']=='Goal' and (fast or (d['escape_seconds']<=10 and not restall))
        results.append(dict(spawn=c['spawn'],case_id=c['case_id'],label=c['label'],outcome=d['outcome'],escape_seconds=d['escape_seconds'],seconds_after_branch=d['seconds']-d['branch_seconds'],restall=restall,matched=bool(matched),qualified=bool(qualified),pose_error=d['pose_error'],velocity_error=d['velocity_error'],observation_error=d['observation_error'],path=str(path)))
    out=dict(training_steps=0,teacher_and_gate_frozen_before_execution=True,training_included=False,n=8,passed=sum(r['qualified'] for r in results),results=results)
    (ROOT/'confirmation-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':
    import sys
    if '--audit' in sys.argv:audit()
    else:prepare()
