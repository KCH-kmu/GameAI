import sys,json,statistics,hashlib
from pathlib import Path
folders=sys.argv[1:];out=Path('Diagnostics/PushImprove23FreshComparison');out.mkdir(exist_ok=True)
s=Path('audit_direction12.py').read_text(encoding='utf-8-sig').replace('Diagnostics/DirectionAudit12',str(out).replace('\\','/')).replace("['20261124-192652','20261124-192849']",repr(folders))
exec(compile(s,'direction19','exec'))
d=json.loads((out/'direction.json').read_text())['summary'];rules=[json.loads((Path('Diagnostics')/f/'rules-evaluation.json').read_text()) for f in folders];routes=[json.loads((Path('Diagnostics')/f/'route-evaluation.json').read_text()) for f in folders]
summary={}
for m in rules[0]['episodes']:
 es=sum([r['episodes'][m] for r in rules],[]);rs=sum([r['episodes'][m] for r in routes],[])
 summary[m]={'n':len(es),**{k:sum(e[k] for e in es) for k in ['success','fell','timeout','aligned_before_moving']},'post_alignment':statistics.mean(e['post_contact_aligned_fraction'] for e in es if e['post_contact_aligned_fraction'] is not None),'post_eligible':sum(e['post_contact_aligned_fraction'] is not None for e in es),'large_wrong_way':sum(e['wrong_degrees']>45 for e in rs),'corridor_entries':sum(e['corridor_entries']>0 for e in rs),'waste':statistics.mean(e['waste'] for e in rs),'direction':d[m]}
# Check identical initial positions for each paired evaluation case.
paired=True
for f in folders:
 starts={}
 for file in (Path('Diagnostics')/f).glob('*.jsonl'):
  for line in file.open():
   r=json.loads(line)
   if r['kind']=='step':starts.setdefault((r['layout'],r['episode']),{}).setdefault(r['model'],{k:r[k] for k in ['agent','ball','goal']})
 for v in starts.values():
  if len(v)!=4:paired=False;continue
  vals=list(v.values());paired &= all(max(abs(vals[0][k][ax]-w[k][ax]) for k in vals[0] for ax in ['x','z'])<1e-3 for w in vals[1:])
res={'folders':folders,'initial_positions_paired':paired,'summary':summary};(out/'combined.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
