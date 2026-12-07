"""Load only verified training episodes; never development or sealed final states."""
import json,hashlib
from pathlib import Path
import numpy as np

def load_policy_recovery_sequences(manifest='Demonstrations/PolicyRecovery/manifest.json',split='Diagnostics/RecoveryGate/split-manifest.json'):
    m=json.loads(Path(manifest).read_text());s=json.loads(Path(split).read_text())
    allowed={r['case_id']:r for r in s['training']};forbidden={r['source_episode'] for k in ['development','sealed_final'] for r in s[k]};seen=set();result=[]
    for entry in m['files']:
        p=Path(entry['file'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Recovery demonstration changed')
        r=json.loads(p.read_text());key=r['case_id'];source=r['source_episode']
        if key not in allowed or key in s['existing20_excluded_from_training'] or source in forbidden or source!=allowed[key]['source_episode'] or source in seen:raise ValueError('Forbidden or duplicate source episode')
        if not r['validated'] or r['outcome']!='Goal' or not r['teacher_only'] or r['partition']!='training':raise ValueError('Unverified recovery teacher')
        case=allowed[key]
        if hashlib.sha256(Path(case['file']).read_bytes()).hexdigest()!=case['sha256']:raise ValueError('Training case changed')
        rows=r['rows'];obs=[np.asarray([x['observations'][i] for x in rows],np.float32) for i in [0,1]];act=np.asarray([x['action'] for x in rows],np.float32)
        if [x.shape for x in obs]!=[(len(rows),250),(len(rows),14)] or act.shape!=(len(rows),2):raise ValueError('Invalid recovery observation schema')
        if not all(np.isfinite(x).all() for x in obs+[act]) or any(x['phase']!='teacher_recovery' for x in rows):raise ValueError('Invalid teacher row')
        decision=np.array([x['decision'] for x in rows]);time=np.array([x['t'] for x in rows])
        if len(rows)<2 or not (np.diff(decision)==1).all() or not (np.diff(time)>0).all():raise ValueError('Invalid sequence order')
        from MazeContactRecovery import contact_targets
        normals,active=contact_targets(rows,r.get('recovery_stage')=='sustained_contact')
        if r.get('recovery_stage')=='sustained_contact' and not active.any():raise ValueError('No verified outward contact target')
        seen.add(source);result.append(dict(case_id=key,spawn=r['spawn'],observations=obs,actions=act,seconds=time-time[0],source=p,contact_normals=normals,contact_active=active))
    if {r['spawn'] for r in result}!={2,4,5,6}:raise ValueError('All four recovery starts require demonstrations')
    return result
