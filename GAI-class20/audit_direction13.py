import json,math,collections
from pathlib import Path
out=Path('Diagnostics/DirectionAudit13');out.mkdir(exist_ok=True)
def sub(a,b):return (a['x']-b['x'],a['z']-b['z'])
def ang(a,b):return math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1]))
def length(a):return math.hypot(*a)
episodes=[]
for folder in ['20261124-200104','20261124-200215']:
 for p in (Path('Diagnostics')/folder).glob('*.jsonl'):
  trace=[]
  for line in p.open():
   r=json.loads(line)
   if r['kind']=='step':trace.append(r);continue
   if not trace:continue
   initial=ang(sub(trace[0]['ball'],trace[0]['goal']),sub(trace[0]['agent'],trace[0]['ball']))
   stop=next((i for i,x in enumerate(trace) if abs(ang(sub(x['ball'],x['goal']),sub(x['agent'],x['ball'])))<=15 and length(sub(x['agent'],x['ball']))<=1.5),len(trace)-1)
   cw=ccw=0
   for a,b in zip(trace[:stop],trace[1:stop+1]):
    d=ang(sub(a['agent'],a['ball']),sub(b['agent'],a['ball']))
    cw+=max(0,-d);ccw+=max(0,d)
   net=ccw-cw
   episodes.append(dict(model=r['model'],folder=folder,layout=r['layout'],episode=r['episode'],initial=initial,net=net,cw=cw,ccw=ccw,success=r['success'],reached=stop<len(trace)-1))
   trace=[]
summary={}
for m in sorted(set(e['model'] for e in episodes)):
 es=[e for e in episodes if e['model']==m and 20<=abs(e['initial'])<=160]
 summary[m]={'eligible':len(es),'net_cw':sum(e['net']<-15 for e in es),'net_ccw':sum(e['net']>15 for e in es),'net_under15':sum(abs(e['net'])<=15 for e in es),'wrong_net_direction':sum(e['initial']*e['net']>0 and abs(e['net'])>15 for e in es)}
 for name,sgn in [('shortest_cw',1),('shortest_ccw',-1)]:
  xs=[e for e in es if e['initial']*sgn>0]
  summary[m][name]={'n':len(xs),'wrong':sum(e['initial']*e['net']>0 and abs(e['net'])>15 for e in xs),'success':sum(e['success'] for e in xs)}
(out/'direction.json').write_text(json.dumps({'definition':'XZ top view x right z up; CW=negative signed angle. Freeze ball per transition; stop at first alignment<=15deg and distance<=1.5. Exclude ambiguous initial angles outside20..160deg. Net direction is a proxy, not necessarily shortest path proof.','summary':summary,'episodes':episodes},indent=2))
print(json.dumps(summary,indent=2))
