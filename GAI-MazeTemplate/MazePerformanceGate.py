"""Candidate acceptance by paired physical outcomes, never demonstration MSE."""
import hashlib,json
from pathlib import Path
import numpy as np
from MazeRolloutProtection import cohort_gate,REFERENCES

MODES=('fixed','low','high')

def assess(before,after):
    reasons=[];cohorts=[]
    if any(r['mode'] not in MODES or r['spawn'] not in range(1,9) or r['outcome'] not in ('Goal','Fall','Timeout','Obstacle') for r in before+after):
        reasons.append('invalid_trial_category')
    def key(r):return r['mode'],r['spawn'],r['slot'],r['seed']
    aa={key(r):r for r in before};bb={key(r):r for r in after}
    if len(aa)!=len(before) or len(bb)!=len(after):reasons.append('duplicate_trial')
    if aa.keys()!=bb.keys():reasons.append('unmatched_trials')
    time_changes=[]
    for mode in MODES:
        for spawn in range(1,9):
            a=[r for r in before if r['mode']==mode and r['spawn']==spawn]
            b=[r for r in after if r['mode']==mode and r['spawn']==spawn]
            if len(a)<8 or len(a)!=len(b):
                reasons.append(f'incomplete:{mode}:{spawn}');continue
            try:g=cohort_gate(a,b,REFERENCES[spawn-1])
            except (ValueError,TypeError):reasons.append(f'invalid:{mode}:{spawn}');continue
            g.update(mode=mode,spawn=spawn);cohorts.append(g)
            if not g['passed']:reasons.append(f'cohort_regressed:{mode}:{spawn}')
            time_changes.append(g['after']['mean_capped']-g['before']['mean_capped'])
    for k,a in aa.items():
        if k not in bb:continue
        b=bb[k]
        if a['outcome']=='Goal' and b['outcome']!='Goal':reasons.append('lost_success:'+str(k))
        if b['outcome']=='Fall' and a['outcome']!='Fall':reasons.append('new_fall:'+str(k))
        if k[0]=='fixed' and a['outcome']==b['outcome']=='Goal' and b['seconds']>a['seconds']+max(.5,.02*a['seconds']):
            reasons.append('fixed_arrival_regressed:'+str(k))
    gain=sum(r['outcome']=='Goal' for r in after)-sum(r['outcome']=='Goal' for r in before)
    mean_change=float(np.mean(time_changes)) if len(time_changes)==24 else None
    preserved=not reasons
    improved=preserved and (gain>0 or mean_change<-.02)
    return dict(preservation_passed=preserved,meaningful_improvement=bool(improved),
        accept_candidate=bool(improved),reasons=reasons,cohorts=cohorts,
        mean_normalized_time_change=mean_change,additional_successes=gain,
        policy=dict(minimum_trials_per_start_mode=8,no_lost_paired_success=True,no_new_paired_fall=True,
                    mean_time_allowance=.02,p95_time_allowance=.05,meaningful_mean_gain=.02,
                    demonstration_error_is_acceptance_criterion=False),
        scope='Empirical full-start validation only, not a guarantee of unseen-state recovery.')

def verify_receipt(receipt,parent,candidate):
    """Verify raw trial files and source/model bindings, then recompute the gate."""
    if receipt.get('parent_digest')!=parent or receipt.get('candidate_digest')!=candidate:return False
    required={'MazePerformanceGate.py','MazeRolloutProtection.py',
        'Assets/AIG-Works/MazeProject/Scripts/FP_0000000_Agent.cs',
        'Assets/AIG-Works/MazeProject/Scripts/MazeStageReward.cs',
        'Assets/AIG-Works/MazeProject/Scripts/MazeMatchedRecovery.cs',
        'Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity',
        'Diagnostics/start-time-references.json'}
    bindings=receipt.get('source_hashes',{})
    if not required<=set(bindings):return False
    models=receipt.get('model_hashes',{})
    if len(models)!=2:return False
    try:
        for p,h in {**bindings,**models}.items():
            if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:return False
        groups={}
        for side in ('before','after'):
            groups[side]=[]
            for entry in receipt[side+'_files']:
                p=Path(entry['path'])
                if hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:return False
                r=json.loads(p.read_text())
                if r.get('teacher') or r.get('source_case'):return False
                groups[side].append(r)
        keyed=lambda rows:{(r['mode'],r['spawn'],r['slot'],r['seed']):r for r in rows}
        a,b=keyed(groups['before']),keyed(groups['after'])
        if a.keys()!=b.keys():return False
        for k,x in a.items():
            y=b[k]
            if x['rows'][0]['observations']!=y['rows'][0]['observations']:return False
            if any(u['gaussian']!=v['gaussian'] or u['sigma']!=v['sigma'] for u,v in zip(x['rows'],y['rows'])):return False
        return assess(groups['before'],groups['after'])['accept_candidate']
    except (KeyError,ValueError,OSError,TypeError):return False
