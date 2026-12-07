"""Read-only checkpoint and trajectory audit. No trainer/optimizer/update calls."""
from pathlib import Path
import json, statistics, hashlib
import numpy as np
ROOT=Path('Diagnostics/TeacherSelection')
MODES=['fixed','low','high','native']
def sources():
    s={f'h{k*20}':Path(f'Diagnostics/HumanGrowth100k/round{k}/rollout') for k in range(1,6)}
    s['h80']=Path('Diagnostics/Human80kRepair/baseline')
    for k in ['local','half','escape','rest','anchored','history','late']:
        s[k]=Path('Diagnostics/Human80kRepair')/('candidates' if k in ['local','half'] else k)
    for k in ['orbit','oldlate']:s[k]=ROOT/'rollout'
    return s
def folder(label,root,mode):return root/((label if not label.startswith('h') or label in ['half','history'] else 'after')+'-'+mode)
def header(p):
    with p.open() as f:s=f.read(2000)
    return json.loads(s.split(',"rows":')[0]+'}')
def matrix():
    rows=[]; manifest=[]
    for label,root in sources().items():
        for mode in MODES:
            eps=[(p,header(p)) for p in folder(label,root,mode).glob('*.json')]
            for spawn in range(1,9):
                group=[(p,d) for p,d in eps if d['spawn']==spawn]
                if not group:continue
                goals=[d for p,d in group if d['outcome']=='Goal']
                row=dict(model=label,mode=mode,spawn=spawn,n=len(group),goals=len(goals),falls=sum(d['outcome']=='Fall' for p,d in group),seconds=statistics.mean(d['seconds'] for d in goals) if goals else None)
                rows.append(row)
                manifest += [dict(model=label,path=str(p),spawn=spawn,mode=mode,seed=d['seed'],outcome=d['outcome']) for p,d in group]
    chosen=[]
    for mode in MODES:
        for spawn in range(1,9):
            options=[r for r in rows if r['mode']==mode and r['spawn']==spawn and r['n']==8]
            options.sort(key=lambda r:(-r['goals'],r['falls'],r['seconds'] or 999))
            if options:chosen.append(dict(mode=mode,spawn=spawn,selected=options[0],alternatives=options[1:],provisional=options[0]['goals']<8 or options[0]['falls']>0))
    (ROOT/'performance.json').write_text(json.dumps(dict(training_steps=0,selection_rule='goals descending; falls ascending; successful mean arrival ascending (within spawn only)',rows=rows,teachers=chosen),indent=2))
    (ROOT/'episode-manifest.json').write_text(json.dumps(manifest,indent=2))
    print('models',len(set(r['model'] for r in rows)),'episodes',sum(r['n'] for r in rows))
    for spawn in range(1,9):print(spawn,' | '.join(f"{c['mode']}:{c['selected']['model']} {c['selected']['goals']}/8 F{c['selected']['falls']}" for c in chosen if c['spawn']==spawn))
    return rows,chosen
if __name__=='__main__':matrix()
