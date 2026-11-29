"""Summarize one 64-start in-editor inference screen without training data."""
import sys,json,math,collections,statistics
from pathlib import Path
def dist(a,b):return math.hypot(a['x']-b['x'],a['z']-b['z'])
def sub(a,b):return (a['x']-b['x'],a['z']-b['z'])
def signed(a,b):return math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1]))
def angle(r):return abs(signed(sub(r['ball'],r['agent']),sub(r['goal'],r['ball'])))
step=sys.argv[1];groups=collections.defaultdict(list);starts={};files=list(Path('Diagnostics').glob('20*/M28_'+step+'_*.jsonl'))
for file in files:
 rows=[]
 for line in file.open():
  r=json.loads(line)
  if r['kind']=='step':rows.append(r);continue
  if not rows:continue
  starts.setdefault((r['layout'],r['episode']),{})[r['model']]={k:rows[0][k] for k in ['agent','ball','goal']}
  moved=next((i for i,x in enumerate(rows) if dist(x['ball'],rows[0]['ball'])>.1),None)
  aligned=next((i for i,x in enumerate(rows) if angle(x)<=15 and dist(x['agent'],x['ball'])<=1.5),None)
  initial=signed(sub(rows[0]['ball'],rows[0]['goal']),sub(rows[0]['agent'],rows[0]['ball']))
  stop=aligned if aligned is not None else len(rows)-1
  net=sum(signed(sub(a['agent'],a['ball']),sub(b['agent'],a['ball'])) for a,b in zip(rows[:stop],rows[1:stop+1]))
  post=[] if moved is None else [x for x in rows[moved:] if dist(x['agent'],x['ball'])<=1.5]
  speeds=[] if moved is None else [math.hypot(x['ballVelocity']['x'],x['ballVelocity']['z']) for x in rows[moved:]]
  groups[r['model']].append({'success':r['success'],'pre':aligned is not None and (moved is None or aligned<=moved),'post':sum(angle(x)<=30 for x in post)/len(post) if post else None,'speed':statistics.mean(speeds) if speeds else None,'slow':sum(s<.15 for s in speeds)/len(speeds) if speeds else None,'wrong':20<=abs(initial)<=160 and initial*net>0 and abs(net)>15})
  rows=[]
summary={m:{'n':len(es),**{k:sum(e[k] for e in es) for k in ['success','pre','wrong']},**{k:statistics.mean(e[k] for e in es if e[k] is not None) for k in ['post','speed','slow']}} for m,es in groups.items()}
assert set(summary)=={'Original','Candidate'} and all(s['n']==64 for s in summary.values()),summary
paired=all(len(v)==2 and max(abs(v['Original'][k][ax]-v['Candidate'][k][ax]) for k in ['agent','ball','goal'] for ax in ['x','z'])<1e-3 for v in starts.values());assert paired
a,b=summary['Original'],summary['Candidate']
flags=[]
if b['success']<a['success']:flags.append('success')
if b['pre']<a['pre']-1:flags.append('prealignment')
if b['wrong']>a['wrong']:flags.append('direction')
if b['post']<a['post']-.01:flags.append('postalignment')
if b['speed']<a['speed']*.98:flags.append('speed')
if b['slow']>a['slow']+.005:flags.append('continuity')
r={'checkpoint_step':step,'paired':paired,'summary':summary,'flags':flags,'note':'64 paired inference episodes; screening only, final full evaluation required. Flags require detailed confirmation, not a statistical significance claim.'}
Path('Diagnostics/Bridge28/monitor-'+step+'.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
