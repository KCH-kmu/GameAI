"""Build explicit, balanced integration inputs; no model or optimizer is created."""
import json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from PrepareTeacherCollection import ROOT
def canonical(path):return str(Path(path).resolve()).lower()
def package():
    audit=json.loads((ROOT/'data-audit.json').read_text());recovery=json.loads((ROOT/'recovery-audit.json').read_text());cases={c['case_id']:c for c in json.loads((ROOT/'recovery-case-manifest.json').read_text())}
    normal=np.load(ROOT/'train-success-candidates.npz');repair=np.load(ROOT/'train-recovery-candidates.npz')
    keep=np.ones(len(normal['take']),dtype=bool);removed=[]
    # Replaced teacher branches must not remain as contradictory imitation targets.
    path_to_take={canonical(m['path']):i for i,m in enumerate(audit['manifest'])}
    for m in recovery['training_manifest']:
        c=cases[m['case_id']];take=path_to_take.get(canonical(c['source_path']))
        if take is None:continue
        indices=np.flatnonzero(normal['take']==take)
        tail=indices[max(0,c['branch']-2):];keep[tail]=False
        removed.append(dict(case_id=c['case_id'],normal_take=take,removed_suffix_rows=len(tail),reason='One physically qualified recovery target; do not mix source policy continuation'))
    data={k:np.concatenate([normal[k][keep],repair[k]]) for k in ['rays','vec','actions','mean','gaussian','sigma','spawn','stage']}
    data['source_kind']=np.r_[np.zeros(keep.sum(),dtype=np.int32),np.ones(len(repair['take']),dtype=np.int32)]
    offset=len(audit['manifest']);data['take']=np.r_[normal['take'][keep],repair['take']+offset]
    # Exact repeated sensor/action records receive one row, not repeated sampling weight.
    unique=[];seen=set();observation_labels={};conflicting=set()
    for i in range(len(data['take'])):
        obs=np.concatenate([data['rays'][i],data['vec'][i]])
        key=hashlib.blake2b(np.round(obs,5).tobytes(),digest_size=16).digest()
        action=data['actions'][i];actkey=np.round(action,4).tobytes();pair=(key,actkey)
        if pair in seen:continue
        seen.add(pair);unique.append(i)
        if key in observation_labels:
            old=observation_labels[key];den=np.linalg.norm(old)*np.linalg.norm(action)
            if den>.05**2 and np.dot(old,action)/den<.5:conflicting.add(key)
        else:observation_labels[key]=action
    # Unresolved identical-input opposing labels are quarantined, not averaged.
    approved=[]
    for i in unique:
        key=hashlib.blake2b(np.round(np.concatenate([data['rays'][i],data['vec'][i]]),5).tobytes(),digest_size=16).digest()
        if key not in conflicting:approved.append(i)
    data={k:v[approved] for k,v in data.items()}
    # Equal spawn; cap recovery at 25%, reducing it when independent takes are scarce.
    # This avoids a single short recovery dominating a spawn's normal successes.
    weight=np.zeros(len(data['take']),np.float64)
    recovery_share={}
    for s in range(1,9):
        mask=data['spawn']==s;kinds=np.unique(data['source_kind'][mask])
        n_recovery=len(np.unique(data['take'][mask&(data['source_kind']==1)]))
        share=.25*min(1,n_recovery/3);recovery_share[str(s)]=share
        for kind in kinds:
            m=mask&(data['source_kind']==kind);takes=np.unique(data['take'][m])
            kind_share=share if kind==1 else 1-share
            for take in takes:
                ix=np.flatnonzero(m&(data['take']==take));weight[ix]=kind_share/(8*len(takes)*len(ix))
    assert np.isclose(weight.sum(),1)
    data['sample_weight']=weight
    np.savez_compressed(ROOT/'integration-train.npz',**data)
    report=dict(training_steps=0,rows=len(weight),normal_rows=int((data['source_kind']==0).sum()),recovery_rows=int((data['source_kind']==1).sum()),removed_source_suffixes=removed,duplicate_rows_removed=int(keep.sum()+len(repair['take'])-len(unique)),opposing_identical_observation_groups_quarantined=len(conflicting),row_count_after_quarantine=len(approved),per_spawn_probability={str(s):float(weight[data['spawn']==s].sum()) for s in range(1,9)},recovery_share_within_spawn=recovery_share,weight_rule='equal spawn; recovery <=25%, scaled by independent recovery takes/3; normal >=75%; equal episode within kind, equal rows within episode',training_labels='actual actions of accepted successful trajectories; pre-noise means and exact noise retained, not substituted/averaged',development_included=False,final_holdouts_included=False,training_npz_sha256=hashlib.sha256((ROOT/'integration-train.npz').read_bytes()).hexdigest(),recovery_episode_metadata=recovery['training_manifest'])
    (ROOT/'integration-package.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['removed_source_suffixes','recovery_episode_metadata']})
if __name__=='__main__':package()
