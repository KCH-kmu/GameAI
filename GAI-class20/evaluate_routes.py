import json,math,statistics,sys
from pathlib import Path

def xz(v):return (v['x'],v['z'])
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def norm(a):return math.hypot(*a)
def angle(a,b):
 n=norm(a)*norm(b)
 return math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(a,b))/n)))) if n>1e-9 else 0

def safe(a,b,g,r=1.25):
 v=sub(a,b);d=norm(v);theta=math.radians(angle(v,sub(b,g)))
 if d<=r:return r-d+r*theta
 t=math.acos(r/d)
 if theta<=t:
  u=sub(b,g);l=norm(u);q=(u[0]*r/l,u[1]*r/l);return norm(sub(v,q))
 return math.sqrt(d*d-r*r)+r*(theta-t)

def corridor(a,b,g):
 v=sub(a,b);u=sub(g,b);d=norm(u);proj=sum(x*y for x,y in zip(v,u))/d
 return 0<proj<d and abs(v[0]*u[1]-v[1]*u[0])/d<1.0

def measure(v,end):
 first=next((i for i,r in enumerate(v) if angle(sub(xz(r['agent']),xz(r['ball'])),sub(xz(r['ball']),xz(r['goal'])))<=15 and norm(sub(xz(r['agent']),xz(r['ball'])))<=1.5),None)
 trace=v if first is None else v[:first+1]
 travel=waste=wrong=0.;entries=0;occupied=corridor(*(xz(v[0][k]) for k in ['agent','ball','goal']))
 for old,new in zip(trace,trace[1:]):
  a=xz(old['agent']);a2=xz(new['agent']);b=xz(old['ball']);g=xz(old['goal']);d=norm(sub(a2,a));travel+=d
  waste+=max(0,d+safe(a2,b,g)-safe(a,b,g))
  wrong+=max(0,angle(sub(a2,b),sub(b,g))-angle(sub(a,b),sub(b,g)))
  inside=corridor(*(xz(new[k]) for k in ['agent','ball','goal']));entries+=int(inside and not occupied);occupied=inside
 return dict(layout=end['layout'],episode=end['episode'],success=end['success'],reached=first is not None,travel=travel,waste=waste,wrong_degrees=wrong,corridor_entries=entries)

if __name__=='__main__':
 p=Path(sys.argv[1]);groups={}
 for file in p.glob('*.jsonl'):
  traces={}
  for line in file.open():
   row=json.loads(line);i=row['episode']
   if row['kind']=='step':traces.setdefault(i,[]).append(row)
   elif row['kind']=='end' and i in traces:groups.setdefault(row['model'],[]).append(measure(traces.pop(i),row))
 summary={}
 for m,eps in groups.items():
  summary[m]={'episodes':len(eps),'reached':sum(e['reached'] for e in eps),'corridor_entry_episodes':sum(e['corridor_entries']>0 for e in eps),'large_wrong_way_episodes':sum(e['wrong_degrees']>45 for e in eps),**{'mean_'+k:statistics.mean(e[k] for e in eps) for k in ['travel','waste','wrong_degrees']}}
 maps={m:{(e['layout'],e['episode']):e for e in eps if e['reached']} for m,eps in groups.items()};keys=set.intersection(*(set(x) for x in maps.values()))
 matched={'n':len(keys),**{m:{k:statistics.mean(x[i][k] for i in keys) for k in ['travel','waste','wrong_degrees']} for m,x in maps.items()}} if keys else {'n':0}
 result={'definition':'Before first <=15deg alignment within 1.5; route waste=sum max(0,travel+remaining_safe_distance_delta), frozen ball per transition, exclusion radius1.25; corridor new entry excludes initial occupancy. Proxy metrics, not a global optimality proof.','summary':summary,'matched_reached':matched,'episodes':groups}
 (p/'route-evaluation.json').write_text(json.dumps(result,indent=2));print(json.dumps({'summary':summary,'matched_reached':matched},indent=2))
