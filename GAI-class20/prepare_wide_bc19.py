from pathlib import Path
import json,hashlib,numpy as np,yaml
from bc_corrected16.pipeline import prepare,corrected_buffer
folder=Path('Diagnostics/20261125-041219')
traces={};ends={}
for f in folder.glob('*.jsonl'):
 for line in f.open():
  r=json.loads(line)
  if r['kind']=='step':traces.setdefault(r['episode'],[]).append(r)
  else:ends[r['episode']]=r
assert len(ends)==80,len(ends)
raw=Path('TrainingData/WideBC19/Raw/WideBC19.demo')
out=Path('TrainingData/WideBC19/WideCorrected.npz')
prepare(raw,out,1)
d=np.load(out); obs_errors=[];action_errors=[]
def observation(r):
 return [(r[k][a]-(r[j][a] if j else 0))/5 for k,j in [('agent',None),('ball','agent'),('goal','ball'),('velocity',None),('ballVelocity',None)] for a in ['x','z']]
mats={i:(np.array([observation(r) for r in rows]),np.array([[r['actionX'],r['actionZ']] for r in rows])) for i,rows in traces.items()}
for x,y,i in zip(d['observations'],d['environment_actions'],d['episode_ids']):
 ox,acts=mats[int(i)];idx=int(((ox-x)**2).sum(axis=1).argmin());obs_errors.append(float(np.max(np.abs(ox[idx]-x))));action_errors.append(float(np.max(np.abs(acts[idx]-y))))
assert max(action_errors)<1e-5,max(action_errors)
# Use only successful, prealigned new episodes. Keep unique existing expert data for central starts.
rules=json.loads((folder/'rules-evaluation.json').read_text())['episodes']['WideBC19ScriptedExpert']
good={e['episode'] for e in rules if e['success'] and e['aligned_before_moving']}
mask=np.isin(d['episode_ids'],list(good)); oldpath=Path('TrainingData/CorrectedBC16/CCWEmphasisActions.npz');old=np.load(oldpath)
_,idx=np.unique(np.stack([old['episode_ids'],old['record_indices']],1),axis=0,return_index=True);idx=np.sort(idx)
combined=Path('TrainingData/WideBC19/MixedCorrected.npz')
np.savez(combined,observations=np.concatenate([d['observations'][mask],old['observations'][idx]]),environment_actions=np.concatenate([d['environment_actions'][mask],old['environment_actions'][idx]]),episode_ids=np.concatenate([d['episode_ids'][mask],old['episode_ids'][idx]+1000]),record_indices=np.concatenate([d['record_indices'][mask],old['record_indices'][idx]]))
meta=json.loads(out.with_suffix('.json').read_text());meta.update(npz_sha256=hashlib.sha256(combined.read_bytes()).hexdigest(),supplemental_source=str(oldpath.resolve()),supplemental_sha256=hashlib.sha256(oldpath.read_bytes()).hexdigest(),new_successful_prealigned_episodes=len(good),old_unique_episodes=30,weighted_pairs=int(mask.sum()+len(idx)),description='Unique pairs only; 80 attempted wide/edge scripted episodes, filtered success and prealignment; plus30 existing central scripted episodes. No human data added.')
meta['raw_source_complete_episodes']=meta['complete_episodes'];meta['raw_source_unique_pairs']=meta['unique_pairs'];meta['complete_episodes']=len(good)+30;meta['unique_pairs']=meta['weighted_pairs']
combined.with_suffix('.json').write_text(json.dumps(meta,indent=2));corrected_buffer(combined,1)
starts=[rows[0] for rows in traces.values()]
report={'attempted':80,'success':sum(r['success'] for r in ends.values()),'accepted':len(good),'ccw_accepted':sum(ends[i]['startAngle']>0 for i in good),'cw_accepted':sum(ends[i]['startAngle']<0 for i in good),'action_max_error':max(action_errors),'observation_max_error':max(obs_errors),'agent_ball_distance_range':[min(r['startRadius'] for r in starts),max(r['startRadius'] for r in starts)],'edge_starts':sum(max(abs(r['agent']['x']),abs(r['agent']['z']))>3.3 for r in starts),'pairs':meta['weighted_pairs']}
Path('TrainingData/WideBC19/validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
for name,strength in [('WideBC19Low',0.1),('WideBC19Medium',0.5)]:
 c=yaml.safe_load(Path('config/pushball_gail_bcintermediate18.yaml').read_text());b=c['behaviors']['PushBall'];b['max_steps']=50000;b['checkpoint_interval']=25000;b['init_path']='Preserved/BeforeWideBC19/checkpoint.pt';b['behavioral_cloning'].update(demo_path=str(combined).replace('\\','/'),strength=strength,steps=40000)
 Path('config/'+name+'.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
