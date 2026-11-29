import json,math,statistics,collections
from pathlib import Path
root=Path('Diagnostics/Recovery12Evaluation');root.mkdir(exist_ok=True)
def norm(v):return math.hypot(v['x'],v['z'])
def dist(a,b):return math.hypot(a['x']-b['x'],a['z']-b['z'])
def angle(r):
 a=(r['agent']['x']-r['ball']['x'],r['agent']['z']-r['ball']['z']);b=(r['ball']['x']-r['goal']['x'],r['ball']['z']-r['goal']['z']);n=math.hypot(*a)*math.hypot(*b);return math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(a,b))/n)))) if n else 180
all=[]
for folder in ['20261124-192652','20261124-192849']:
 for p in (Path('Diagnostics')/folder).glob('*.jsonl'):
  traces={}
  for line in p.open():
   r=json.loads(line);ep=r['episode']
   if r['kind']=='step':traces.setdefault(ep,[]).append(r);continue
   v=traces.pop(ep,[])
   if not v:continue
   tail=[x for x in v if x['t']>=v[-1]['t']-5]
   med=lambda f:statistics.median(f(x) for x in tail)
   d=med(lambda x:dist(x['agent'],x['ball']));a=med(angle);speed=med(lambda x:norm(x['velocity']));ballspeed=med(lambda x:norm(x['ballVelocity']));act=med(lambda x:math.hypot(x['actionX'],x['actionZ']))
   moved=max(dist(x['ball'],v[0]['ball']) for x in v);progress=dist(v[0]['ball'],v[0]['goal'])-dist(v[-1]['ball'],v[-1]['goal'])
   kind='success' if r['success'] else 'boundary' if r['fell'] else 'aligned_gap' if a<=15 and d>1.05 and speed<.1 else 'contact_stall' if d<=1.1 and ballspeed<.1 else 'misaligned_stall' if speed<.1 else 'moving_timeout'
   all.append(dict(model=r['model'],folder=folder,layout=r['layout'],episode=ep,kind=kind,success=r['success'],timeout=r['timeout'],fell=r['fell'],tail_distance=d,tail_angle=a,tail_agent_speed=speed,tail_ball_speed=ballspeed,tail_action=act,max_ball_displacement=moved,goal_progress=progress,initial_angle=angle(v[0])))
summary={}
for m in sorted(set(x['model'] for x in all)):
 es=[x for x in all if x['model']==m];fail=[x for x in es if not x['success']];to=[x for x in fail if x['timeout']]
 summary[m]={'episodes':len(es),'failure_categories':dict(collections.Counter(x['kind'] for x in fail)),'timeouts_without_ball_movement':sum(x['max_ball_displacement']<=.1 for x in to),'timeouts_still_last5sec':sum(x['tail_agent_speed']<.1 for x in to),'timeout_medians':{k:statistics.median(x[k] for x in to) for k in ['tail_distance','tail_angle','tail_agent_speed','tail_ball_speed','tail_action','goal_progress']}}
(root/'analysis.json').write_text(json.dumps({'summary':summary,'episodes':all},indent=2));print(json.dumps(summary,indent=2))
