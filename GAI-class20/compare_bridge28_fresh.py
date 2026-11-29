import sys, json, math, statistics, collections
from pathlib import Path

folders=sys.argv[1:]
out=Path('Diagnostics/Bridge28FreshComparison');out.mkdir(exist_ok=True)
source=Path('audit_direction12.py').read_text(encoding='utf-8-sig')
source=source.replace('Diagnostics/DirectionAudit12',str(out).replace('\\','/')).replace("['20261124-192652','20261124-192849']",repr(folders))
exec(compile(source,'direction24','exec'))
direction=json.loads((out/'direction.json').read_text())['summary']
rules=collections.defaultdict(list); continuity=collections.defaultdict(list); paired=True
for folder in folders:
 p=Path('Diagnostics',folder)
 for model,es in json.loads((p/'rules-evaluation.json').read_text())['episodes'].items():rules[model]+=es
 starts={}
 for f in p.glob('*.jsonl'):
  rows=[]
  for line in f.open():
   r=json.loads(line)
   if r['kind']=='step':
    rows.append(r);starts.setdefault((r['layout'],r['episode']),{}).setdefault(r['model'],{k:r[k] for k in ['agent','ball','goal']});continue
   if not rows:continue
   moved=next((i for i,v in enumerate(rows) if math.hypot(v['ball']['x']-rows[0]['ball']['x'],v['ball']['z']-rows[0]['ball']['z'])>.1),None)
   if moved is not None:
    speed=[math.hypot(v['ballVelocity']['x'],v['ballVelocity']['z']) for v in rows[moved:]]
    continuity[r['model']].append(dict(mean_ball_speed=statistics.mean(speed),slow_fraction=sum(s<.15 for s in speed)/len(speed),no_slow_samples=all(s>=.15 for s in speed),speed_drop_events=sum(a>.15 and b<=.15 for a,b in zip(speed,speed[1:]))))
   rows=[]
 for states in starts.values():
  values=list(states.values())
  paired &= len(values)==3 and all(max(abs(values[0][k][ax]-v[k][ax]) for k in values[0] for ax in ['x','z'])<1e-3 for v in values[1:])
summary={}
for model,es in rules.items():
 cs=continuity[model]
 summary[model]={'episodes':len(es),**{k:sum(e[k] for e in es) for k in ['success','timeout','fell','aligned_before_moving']},'post_alignment':statistics.mean(e['post_contact_aligned_fraction'] for e in es if e['post_contact_aligned_fraction'] is not None),'direction':direction[model],'continuity':{'moved_episodes':len(cs),'no_slow_episodes':sum(c['no_slow_samples'] for c in cs),**{k:statistics.mean(c[k] for c in cs) for k in ['mean_ball_speed','slow_fraction','speed_drop_events']}}}
result={'folders':folders,'initial_positions_paired':paired,'summary':summary,'continuity_definition':'Episode means of physics samples after first displacement >0.1; slow speed <0.15; no-movement episodes excluded from speed means and explicitly counted. Gate-switch count is not reconstructed here; speed and slowdown are directly measured in both models.'}
(out/'comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))





