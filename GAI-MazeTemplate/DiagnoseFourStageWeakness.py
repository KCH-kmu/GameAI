"""Read-only trajectory analysis. No training, rollout, or model mutation."""
from pathlib import Path
from collections import Counter
import numpy as np,json
from MazeScopedReplayData import read,save,C
R=Path('Diagnostics/FourStagePPO/weakness');R.mkdir(exist_ok=True)
allrows=[]
for iteration in [0,2,15]:
    ds=[read(p) for p in (C/f'fourstage/r{iteration}').glob('*.json')]
    for d in ds:
        rr=d['rows'];p=np.array([r['position'] for r in rr])[:,[0,2]];t=np.array([r['t'] for r in rr]);a=np.array([r['applied_movement'] for r in rr]);dt=np.r_[.1,np.diff(t)];speed=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1)/np.maximum(dt[1:],1e-6)]
        stall=(speed<.15)&(np.linalg.norm(a,axis=1)>.2);longest=cur=0;start=beststart=bestend=0
        for i,x in enumerate(stall):
            if x:
                if cur==0:start=i
                cur+=dt[i]
                if cur>longest:longest=cur;beststart=start;bestend=i
            else:cur=0
        wallpush=np.zeros(len(rr),bool);names=Counter()
        for i,r in enumerate(rr):
            if r['contactAge']>.21:continue
            for c in r['contacts']:
                normal=np.array(c['normal'])[[0,2]]
                if np.linalg.norm(normal)>.5 and normal@a[i]<-.2:
                    wallpush[i]=True;names[c['name']]+=1
        times={str(s):next((r['t'] for r in rr if r['highest_stage']>=s),None) for s in range(1,5)}
        last=t>=t[-1]-20;cells=Counter(map(tuple,np.round(p[last]*2).astype(int)));cell,count=cells.most_common(1)[0]
        allrows.append(dict(round=iteration,spawn=d['spawn'],slot=d['slot'],outcome=d['outcome'],seconds=d['seconds'],stage=d['highest_stage'],entry_times=times,stalled_seconds=float(dt[stall].sum()),wall_push_seconds=float(dt[wallpush].sum()),longest_stall_seconds=float(longest),stall_start_time=float(t[beststart]),stall_end_time=float(t[bestend]),stall_position=p[beststart].tolist(),stall_action=a[beststart].tolist(),push_walls=dict(names),final_position=p[-1].tolist(),last20_hotspot=(np.array(cell)/2).tolist(),last20_hotspot_fraction=count/int(last.sum()),observations_recorded=sum(bool(r['observations']) for r in rr)))
summary=[]
for iteration in [0,2,15]:
    for s in range(1,9):
        rows=[r for r in allrows if r['round']==iteration and r['spawn']==s]
        failed=[r for r in rows if r['outcome']!='Goal'];representative=max(failed or rows,key=lambda r:r['longest_stall_seconds'])
        summary.append(dict(round=iteration,spawn=s,goals=sum(r['outcome']=='Goal' for r in rows),mean_stalled_seconds=float(np.mean([r['stalled_seconds'] for r in rows])),mean_wall_push_seconds=float(np.mean([r['wall_push_seconds'] for r in rows])),representative=representative))
save(R/'trajectory-analysis.json',dict(episodes=allrows,summary=summary,training_updates=0,limitations='Compact evaluation records sensors only at initial decision; positions/actions/contacts remain complete. No sensor blindness or gradient conflicts can be established from omitted observations.'))
for r in summary:
    if r['round']==15:
        q=r['representative'];print(json.dumps(dict(spawn=r['spawn'],goals=r['goals'],mean_stall=round(r['mean_stalled_seconds'],1),mean_wall_push=round(r['mean_wall_push_seconds'],1),representative=dict(slot=q['slot'],outcome=q['outcome'],stage=q['stage'],longest_stall=round(q['longest_stall_seconds'],1),at=q['stall_position'],action=q['stall_action'],walls=q['push_walls'],entries=q['entry_times'])),ensure_ascii=False))
