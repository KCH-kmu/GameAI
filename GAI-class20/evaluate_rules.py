import json, math, statistics, sys
from pathlib import Path

directory = Path(sys.argv[1])
def dist(a,b): return math.hypot(a['x']-b['x'],a['z']-b['z'])
def angle(r):
    u=(r['ball']['x']-r['agent']['x'],r['ball']['z']-r['agent']['z'])
    v=(r['goal']['x']-r['ball']['x'],r['goal']['z']-r['ball']['z'])
    n=math.hypot(*u)*math.hypot(*v)
    return math.degrees(math.acos(max(-1,min(1,(u[0]*v[0]+u[1]*v[1])/n)))) if n>1e-8 else 180
groups={}
for p in directory.glob('*.jsonl'):
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    for end in (r for r in rows if r['kind']=='end'):
        v=[r for r in rows if r['kind']=='step' and r['episode']==end['episode']]
        if not v: continue
        moved=next((i for i,r in enumerate(v) if dist(r['ball'],v[0]['ball'])>0.1),None)
        aligned=next((i for i,r in enumerate(v) if angle(r)<=15 and dist(r['agent'],r['ball'])<=1.5),None)
        post=[] if moved is None else [r for r in v[moved:] if dist(r['agent'],r['ball'])<=1.5]
        path=sum(dist(a['agent'],b['agent']) for a,b in zip(v,v[1:]))
        result=dict(layout=end['layout'],episode=end['episode'],initial_angle=angle(v[0]),success=end['success'],timeout=end['timeout'],fell=end['fell'],seconds=end['t'],travel=path,
            ball_moved=moved is not None,aligned_before_moving=aligned is not None and (moved is None or aligned<=moved),
            first_movement_angle=None if moved is None else angle(v[max(0,moved-1)]),
            post_contact_aligned_fraction=None if not post else sum(angle(r)<=30 for r in post)/len(post))
        groups.setdefault(end['model'],[]).append(result)
summary={}
for model,eps in groups.items():
    success=[r for r in eps if r['success']]
    summary[model]={'episodes':len(eps),**{k:sum(r[k] for r in eps) for k in ['success','timeout','fell','ball_moved','aligned_before_moving']},
        'mean_seconds':statistics.mean(r['seconds'] for r in eps),
        'mean_success_seconds':statistics.mean(r['seconds'] for r in success) if success else None,
        'mean_success_travel':statistics.mean(r['travel'] for r in success) if success else None}
    for k in ['first_movement_angle','post_contact_aligned_fraction']:
        values=[r[k] for r in eps if r[k] is not None]
        summary[model]['mean_'+k]=statistics.mean(values) if values else None
report={'criteria':{'alignment_degrees':15,'near_distance':1.5,'movement_threshold':0.1,'post_contact_alignment_degrees':30},'summary':summary,'episodes':groups}
(directory/'rules-evaluation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(summary,indent=2))
