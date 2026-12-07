"""Package real TRAIN teacher-to-accepted rollouts; never label failed handoffs as success."""
from pathlib import Path
import numpy as np
from MazeScopedReplayData import read,save,sha,C
R=Path('Diagnostics/RecoveryLifecycleV2')
manifest=read(R/'handoff-manifest.json')
traces={d['slot']:(p,d) for p in (C/'lifecycle-v2/handoff-train').glob('*.json') for d in [read(p)]}
allowed={c['case_id'] for c in read('Diagnostics/ScopedReplay/cases.json') if c['split']=='train'}
records=[];approved=[];rejected=[]
for slot,m in enumerate(manifest):
    path,d=traces[slot];cid=m['case_id'];assert cid in allowed
    seq=read(m['sequence']);assert seq['split']=='train'
    if d['outcome']!='Goal':
        rejected.append(dict(case_id=cid,spawn=m['spawn'],reason='accepted_policy_failed_after_handoff',outcome=d['outcome'],trace=str(path)));continue
    prefix=[r for r in seq['rows'][:seq['handoff_index']] if r['phase']=='model_recovery']
    tail=[r for r in d['rows'] if r['phase']=='model_recovery']
    assert prefix and tail and d['observation_error']<=.02 and d['pose_error']<=.01
    assert prefix[-1]['t']<tail[0]['t']
    for rows,gain in [(prefix,1),(tail,0)]:
        for row in rows:
            assert [len(o) for o in row['observations']]==[250,242]
            assert max(map(abs,row['sigma']))==0
            records.append((row,m['spawn'],slot,gain))
    approved.append(dict(case_id=cid,spawn=m['spawn'],teacher_rows=len(prefix),accepted_tail_rows=len(tail),teacher_source=seq['source'],teacher_sha256=seq['source_sha256'],tail_source=str(path),tail_sha256=sha(path),handoff_verified=True,global_goal=True))
assert len(approved)==8 and len(rejected)==9
np.savez_compressed(R/'verified-handoffs-train.npz',rays=np.array([r['observations'][0] for r,_,_,_ in records],dtype=np.float32),vec=np.array([r['observations'][1] for r,_,_,_ in records],dtype=np.float32),action=np.array([r['applied_movement'] for r,_,_,_ in records],dtype=np.float32),spawn=np.array([s for _,s,_,_ in records]),case=np.array([s for _,_,s,_ in records]),recovery_mode=np.array([g for _,_,_,g in records],dtype=np.float32))
save(R/'verified-handoffs-manifest.json',dict(split='train',training_updates=0,validation_used=False,final20_used=False,new_human_recordings=0,replayed_teacher_prefix=True,new_accepted_tail=True,rows=len(records),approved=approved,rejected=rejected,mode_targets='teacher1, accepted0; supervised handoff labels only, no forced runtime switch',ready_for_full_retraining=False,reason='9/17 handoffs fail and support candidate loses normal S1 success'))
print('Verified sequences',len(approved),'rejected',len(rejected),'real rows',len(records))
