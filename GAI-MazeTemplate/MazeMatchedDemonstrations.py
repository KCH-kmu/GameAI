"""Read verified, same-decision JSON recovery sequences without legacy .demo shift.

Explicit dataset reader only. Never installs itself into a trainer; held-out
episodes remain excluded and no model update occurs on import or load.
"""
import hashlib,json
from pathlib import Path
import numpy as np

def load_matched_sequences(manifest='Demonstrations/MatchedRecovery/manifest.json',split='Diagnostics/MatchedRecovery/split-manifest.json'):
    entries=json.loads(Path(manifest).read_text())['files']
    partition=json.loads(Path(split).read_text())
    allowed={r['case_id'] for r in partition['demonstration']}
    forbidden={r['case_id'] for r in partition['held_out']}
    seen=set();result=[]
    for entry in entries:
        p=Path(entry['file'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Sequence hash mismatch')
        r=json.loads(p.read_text());key=r['case_id']
        if key in forbidden or key not in allowed or r.get('held_out'):raise ValueError('Held-out/unknown case cannot enter replay')
        if key in seen:raise ValueError('Duplicate recovery source episode')
        seen.add(key)
        if not r.get('validated') or r['outcome']!='Goal' or not r.get('teacher_only'):raise ValueError('Unverified teacher episode')
        rows=r['rows']
        if any(x['phase']!='teacher_recovery' for x in rows):raise ValueError('Policy prefix leaked into teacher targets')
        obs=[np.asarray([x['observations'][i] for x in rows],np.float32) for i in [0,1]]
        act=np.asarray([x['action'] for x in rows],np.float32)
        if [x.shape for x in obs]!=[(len(rows),250),(len(rows),14)] or act.shape!=(len(rows),2):raise ValueError('Wrong observation/action schema')
        if not all(np.isfinite(x).all() for x in obs+[act]):raise ValueError('Nonfinite data')
        decision=np.array([x['decision'] for x in rows]);time=np.array([x['t'] for x in rows])
        if not (np.diff(decision)==1).all() or not (np.diff(time)>0).all():raise ValueError('Broken action sequence')
        result.append(dict(case_id=key,spawn=r['spawn'],observations=obs,actions=act,seconds=time-time[0],source=p))
    return result
