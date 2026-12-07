"""Unique, provenance-bearing BC replay. No spatial correction masks or runtime hints."""
import json,re,hashlib
from pathlib import Path
import numpy as np
from mlagents.trainers.demo_loader import get_demo_files
from mlagents.trainers.buffer import AgentBuffer,BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazeAlignedDemonstrations import aligned_demo_to_buffer
from MazeSharedDemonstrations import SPAWN_KEY,PRESERVE_KEY
SOURCE_KEY='maze_source_row_id'
FILE_KEY='maze_source_file_id'
EPISODE_KEY='maze_source_episode_id'
ROW_KEY='maze_source_local_row'
REPAIR_KEY='maze_supervise_expert'
VERIFIED_KEY='maze_verified_handoff'
FOCUS_KEY='maze_focused_recovery'
PHASE_KEY='maze_recovery_phase'
KIND_KEY='maze_bc_kind'
MANIFEST=Path('Demonstrations/VerifiedRecovery/manifest.json')

def select_unique(spawns,retain,verified,weights,budget=4096,seed=41):
    rng=np.random.default_rng(seed);selected=[]
    size=min(budget,min(int((spawns==s).sum()) for s in range(1,9)))
    if size<512:raise ValueError('Insufficient independent samples for balanced replay')
    for s in range(1,9):
        pool=np.flatnonzero(spawns==s);chosen=[]
        for flag,quota in [(verified, min(1024,size//4)),(retain,min(1024,size//4))]:
            available=pool[flag[pool]&~np.isin(pool,chosen)]
            if len(available):chosen.extend(rng.choice(available,min(quota,len(available)),replace=False,p=weights[available]/weights[available].sum()).tolist())
        available=pool[~np.isin(pool,chosen)];count=size-len(chosen)
        chosen.extend(rng.choice(available,count,replace=False,p=weights[available]/weights[available].sum()).tolist())
        selected.extend(chosen)
    selected=np.asarray(selected);assert len(selected)==len(np.unique(selected))
    return selected

def prepared_demo_to_buffer(path,sequence_length,expected_behavior_spec=None):
    if sequence_length!=1:raise ValueError('Prepared replay currently supports feed-forward policy only')
    inputs=[(f,None) for f in sorted(get_demo_files(path))]
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8')) if MANIFEST.exists() else {'files':[]}
    for entry in manifest['files']:
        f=entry['file']
        if not entry.get('validated') or entry.get('outcome')!='Goal':raise ValueError('Unvalidated recovery manifest entry')
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Recovery demo hash mismatch')
        inputs.append((f,entry))
    chunks=[];metadata=[];records=[];offset=0;spec=None
    for file,entry in inputs:
        spec,b=aligned_demo_to_buffer(file,1,expected_behavior_spec or spec)
        name=Path(file).stem;m=re.search(r'S(\d+)',name)
        s=int(entry['spawn']) if entry else int(m.group(1)) if m else int(name[-2:])%8+1
        retain=name.startswith('Keep') or name.startswith('Ret')
        kind=0 if retain else 5 if name.startswith('Orbit') else 4 if name.startswith('Late') else 2 if name.startswith(('Junc','R')) else 3 if name.startswith('Floor') else 1
        n=b.num_experiences;v=np.asarray(b[ObsUtil.get_name_at(1)]);a=np.asarray(b[BufferKey.CONTINUOUS_ACTION])
        if not np.isfinite(v).all() or not np.isfinite(a).all():raise ValueError('Non-finite demonstration')
        ep=np.concatenate([[0],np.cumsum(np.asarray(b[BufferKey.DONE],dtype=int)[:-1])])
        floor=np.any(v[:,6:14]<.5,axis=1);slow=(np.linalg.norm(v[:,4:6]*6,axis=1)<.3)&(np.linalg.norm(a,axis=1)>.1)
        weight=np.where(floor,4.,np.where(slow,2.,1.))/np.sqrt(n)
        file_id=len(records)
        records.append({'file':str(file),'file_id':file_id,'spawn':s,'raw_rows':n,'kind':kind,'verified_handoff':entry is not None,'sha256':hashlib.sha256(Path(file).read_bytes()).hexdigest()})
        focus=bool(entry and entry.get('focused_recovery',False))
        phase=np.zeros(n,dtype=int)
        if focus:
            trace=Path(entry['trace'])
            if hashlib.sha256(trace.read_bytes()).hexdigest()!=entry['trace_sha256']:raise ValueError('Focused recovery trace hash mismatch')
            times=np.array([r['t'] for r in json.loads(trace.read_text())['rows']])
            if len(times)!=n:raise ValueError('Focused trace row count mismatch')
            phase=np.where(times<2.,1,2)
        metadata.append({SPAWN_KEY:np.full(n,s),PRESERVE_KEY:np.full(n,retain,dtype=np.float32),KIND_KEY:np.full(n,kind),SOURCE_KEY:np.arange(offset,offset+n),FILE_KEY:np.full(n,file_id),EPISODE_KEY:ep,ROW_KEY:np.arange(n),REPAIR_KEY:np.full(n,not retain,dtype=np.float32),VERIFIED_KEY:np.full(n,entry is not None,dtype=np.float32),FOCUS_KEY:np.full(n,focus,dtype=np.float32),PHASE_KEY:phase,'weight':weight})
        chunks.append(b);offset+=n
    meta={k:np.concatenate([m[k] for m in metadata]) for k in metadata[0]}
    ix=select_unique(meta[SPAWN_KEY],meta[PRESERVE_KEY]>0,meta[VERIFIED_KEY]>0,meta['weight'])
    result=AgentBuffer()
    for key in chunks[0].keys():result[key].extend(np.concatenate([np.asarray(b[key]) for b in chunks])[ix])
    for key,value in meta.items():
        if key!='weight':result[key].extend(value[ix])
    for record in records:record['selected_rows']=int((meta[FILE_KEY][ix]==record['file_id']).sum())
    report={'raw_rows':offset,'selected_rows':len(ix),'unique_source_rows':len(np.unique(ix)),'max_source_repeats':1,'per_spawn':[{'spawn':s,'rows':int((meta[SPAWN_KEY][ix]==s).sum()),'expert_targets':int(((meta[SPAWN_KEY][ix]==s)&(meta[REPAIR_KEY][ix]>0)).sum()),'verified_handoff_rows':int(((meta[SPAWN_KEY][ix]==s)&(meta[VERIFIED_KEY][ix]>0)).sum())} for s in range(1,9)],'files':records,'rule':'No replacement within BC replay. Shuffling cannot create repeated source rows in an epoch/minibatch. Verified recovery and retention reserve quotas; remaining slots use independent rows.'}
    out=Path('Diagnostics/DataPreparation');out.mkdir(exist_ok=True,parents=True);(out/'prepared-data-audit.json').write_text(json.dumps(report,indent=2))
    return spec,result
