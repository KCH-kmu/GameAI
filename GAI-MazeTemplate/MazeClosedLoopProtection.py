"""Outcome/trajectory gates, independent of expert action regression loss."""
import numpy as np
from MazeRolloutProtection import rollout_gate,cohort_gate,REFERENCES,region_seconds

def trajectory_metrics(tail):
    if not tail or len(tail)<2:raise ValueError('Full trajectory required')
    t=np.array([r['t'] for r in tail]);p=np.array([[r['x'],r['z']] for r in tail]);dt=np.diff(t)
    v=np.array([[r['vx'],r['vz']] for r in tail]);a=np.array([[r['ax'],r['az']] for r in tail])
    if not all(np.isfinite(x).all() for x in [t,p,v,a]) or t[0]>.25 or (dt<=0).any() or dt.max()>.25:raise ValueError('Invalid/coarse/incomplete trajectory')
    slow=(np.linalg.norm(v[:-1],axis=1)<.3)&(np.linalg.norm(a[:-1],axis=1)>.1)
    longest=current=0.
    for d,s in zip(dt,slow):
        current=current+d if s else 0.;longest=max(longest,current)
    # Captures moving loops missed by velocity-only stall detection. Not distance-to-goal.
    loop_windows=0
    for i in range(len(t)):
        j=np.searchsorted(t,t[i]+5)
        if j>=len(t):break
        length=np.linalg.norm(np.diff(p[i:j+1],axis=0),axis=1).sum()
        if length>3 and np.linalg.norm(p[j]-p[i])<1:loop_windows+=1
    return dict(longest_stall=float(longest),total_stall=float(dt[slow].sum()),loop_windows=int(loop_windows))

def closed_loop_gate(before,after):
    base=rollout_gate(before,after);checks=[]
    for mode in ['fixed','low','high']:
        for spawn in range(1,9):
            a=[r for r in before if r['mode']==mode and r['spawn']==spawn]
            b=[r for r in after if r['mode']==mode and r['spawn']==spawn]
            reasons=[]
            if not a or not b:reasons.append('missing_cohort')
            else:
                for seed in sorted(set(r['seed'] for r in a+b)):
                    aa=[r for r in a if r['seed']==seed];bb=[r for r in b if r['seed']==seed]
                    g=cohort_gate(aa,bb,REFERENCES[spawn-1])
                    if not g['passed']:reasons.append('seed_'+str(seed)+':'+','.join(g['reasons']))
                ma=[trajectory_metrics(r['tail']) for r in a];mb=[trajectory_metrics(r['tail']) for r in b]
                for center in [(-12,-5),(-20,-20.5),(20,20.5),(6,5.5),(11.9,10.5),(20,-10.5),(4.5,1.1)]:
                    da=[region_seconds(r['tail'],center) for r in a];db=[region_seconds(r['tail'],center) for r in b]
                    for q in [.95,1.]:
                        if np.quantile(db,q)>np.quantile(da,q)+.5:reasons.append(f'corner_{center}_dwell_q{q}_increased')
                for metric in ['longest_stall','total_stall','loop_windows']:
                    tolerance=0 if metric=='loop_windows' else .5
                    for q in [.95,1.]:
                        if np.quantile([r[metric] for r in mb],q)>np.quantile([r[metric] for r in ma],q)+tolerance:
                            reasons.append(f'{metric}_q{q}_increased')
            checks.append(dict(mode=mode,spawn=spawn,passed=not reasons,reasons=reasons))
    return dict(passed=base['passed'] and all(x['passed'] for x in checks),original_gate=base,trajectory_checks=checks,
        note='Conservative regression screen; stochastic sample differences are not causal proof. Requires separate local recovery validation before training approval.')

def local_recovery_gate(cases):
    """Same reachable state, per-case common noise, no teacher during evaluation.

    Escape must be measured as leaving the contact region, then remaining outside
    for 2s. Goal/fall/timeout come from an uninterrupted continuation to episode end.
    Scalar fields must come from an instrumented rollout, never BC predictions.
    """
    reasons=[];improved={1:False,4:False}
    required={(s,m) for s in [1,4,5,6,8] for m in ['fixed','low','high']}
    present={(r['spawn'],r['mode']) for r in cases}
    if not required<=present:reasons.append('missing_local_recovery_cohorts')
    if any(sum((r['spawn'],r['mode'])==key for r in cases)<8 for key in required):reasons.append('insufficient_local_trials')
    ids=[r.get('case_id') for r in cases]
    if len(ids)!=len(set(ids)):reasons.append('duplicate_local_cases')
    for r in cases:
        if not all(r.get(k) for k in ['matched_initial_state','matched_noise','no_teacher','continued_to_terminal','evidence_verified','held_out']):
            reasons.append('unverified_case:'+str(r.get('case_id')));continue
        a,b=r['before'],r['after']
        if any(not np.isfinite(x[k]) or x[k]<0 for x in [a,b] for k in ['escape_seconds','normalized_time','reentries','falls']):
            reasons.append('invalid_measurement:'+r['case_id']);continue
        if (a['goal'] and not b['goal']) or b['falls']>a['falls'] or b['timeout']>a['timeout']:reasons.append('lost_safety_or_goal:'+r['case_id'])
        if b['escape_seconds']>a['escape_seconds']+.5 or b['reentries']>a['reentries']:reasons.append('recovery_regressed:'+r['case_id'])
        if a['goal'] and b['goal'] and b['normalized_time']>a['normalized_time']+.02:reasons.append('arrival_regressed:'+r['case_id'])
        if r['spawn'] in improved and b['goal'] and (not a['goal'] or b['escape_seconds']<=a['escape_seconds']-1):improved[r['spawn']]=True
    if not all(improved.values()):reasons.append('no_demonstrated_improvement_for_both_1_and_4')
    return dict(passed=not reasons,reasons=reasons,improved=improved)
