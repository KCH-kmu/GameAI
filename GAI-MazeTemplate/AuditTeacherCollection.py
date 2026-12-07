"""Validate and package recorded inference, never train."""
import json,hashlib,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
ROOT=Path('Diagnostics/TeacherCollection')
def header(p):
    with p.open() as f:s=f.read(2400)
    return json.loads(s.split(',"rows":')[0]+'}')
def summarize():
    jobs=json.loads((ROOT/'collection-jobs.json').read_text());stats=[]
    for job in jobs:
        files=list((ROOT/job['run']).glob('*.json'));ds=[header(p) for p in files]
        for s in range(1,9):
            sub=[d for d in ds if d['spawn']==s];goals=[d for d in sub if d['outcome']=='Goal']
            stats.append(dict(run=job['run'],split=job['split'],spawn=s,mode=job['entries'][0]['mode'],n=len(sub),goals=len(goals),falls=sum(d['outcome']=='Fall' for d in sub),seconds=statistics.mean(d['seconds'] for d in goals) if goals else None))
    (ROOT/'collection-progress-summary.json').write_text(json.dumps(stats,indent=2))
    print('recorded',sum(s['n'] for s in stats),'goals',sum(s['goals'] for s in stats),'falls',sum(s['falls'] for s in stats))
    for s in [1,4]:print('priority',s,[(r['run'],r['goals'],r['n'],r['falls']) for r in stats if r['spawn']==s and r['mode']=='native'])
    return stats
def validate():
    jobs=json.loads((ROOT/'collection-jobs.json').read_text());manifest=[];issues=[];total=0;groups=defaultdict(set)
    arrays={split:defaultdict(list) for split in ['train','development']}
    for job in jobs:
      for p in sorted((ROOT/job['run']).glob('*.json')):
        d=json.loads(p.read_text());rows=d['rows'];entry=job['entries'][d['slot']];err=[]
        if d['teacher'] or d['branched']:err.append('unexpected guided/prefix collection')
        if (d['label'],d['spawn'],d['seed'],d['mode'])!=(entry['label'],entry['spawn'],entry['seed'],entry['mode']):err.append('manifest mismatch')
        groups[job['split']].add((d['spawn'],d['seed']))
        for i,row in enumerate(rows):
            obs=row['observations']
            if len(obs)!=2 or [len(o) for o in obs]!=[250,242]:err.append(f'incomplete observations at {i}');break
            allnums=np.array(obs[0]+obs[1]+row['mean']+row['gaussian']+row['action'],dtype=float)
            if not np.isfinite(allnums).all():err.append('nonfinite');break
            expected=np.clip(np.array(row['mean'])+np.array(row['gaussian'])*np.array(row['sigma']),-1,1)
            if np.max(np.abs(expected-row['action']))>2e-6:err.append('action/noise mismatch');break
            applied=np.array(row['action']);applied/=max(1,np.linalg.norm(applied))
            if np.max(np.abs(applied-row['applied_movement']))>2e-6:err.append('movement mismatch');break
        if d['outcome']=='Goal' and d['highest_stage']<2:err.append('goal without stage2')
        if d['stage_reward']>.20001:err.append('repeated stage reward')
        item=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),split=job['split'],model=d['label'],spawn=d['spawn'],seed=d['seed'],mode=d['mode'],outcome=d['outcome'],rows=len(rows),complete=not err,errors=err)
        manifest.append(item);total+=len(rows)
        if err:issues.append(item)
        if not err and d['outcome']=='Goal':
            a=arrays[job['split']];take=len(manifest)-1
            for row in rows[2:]: # initial unpopulated ray stacks are not imitation targets
                for key,val in [('rays',row['observations'][0]),('vec',row['observations'][1]),('actions',row['action']),('mean',row['mean']),('gaussian',row['gaussian']),('sigma',row['sigma']),('applied',row['applied_movement']),('spawn',d['spawn']),('take',take),('stage',row['highest_stage'])]:a[key].append(val)
    overlap=groups['train']&groups['development']
    for split,a in arrays.items():
        converted={k:np.asarray(v,dtype=np.int32 if k in ['spawn','take','stage'] else np.float32) for k,v in a.items()}
        np.savez_compressed(ROOT/(split+'-success-candidates.npz'),**converted)
    hashes=json.loads((ROOT/'preservation.json').read_text());unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    report=dict(training_steps=0,episodes=len(manifest),total_decision_rows=total,successful_complete_episodes=sum(m['complete'] and m['outcome']=='Goal' for m in manifest),issues=issues,train_development_seed_overlap=len(overlap),models_unchanged=unchanged,manifest=manifest,action_labels='Actual component-clipped actions; applied magnitude-clipped movement and pre-noise mean retained separately. Stochastic success labels require balanced sampling/rollout protection, not blind averaging.')
    (ROOT/'data-audit.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['manifest','issues','action_labels']});print('issues',len(issues))
if __name__=='__main__':
    import sys
    if '--validate' in sys.argv:validate()
    else:summarize()
