"""Measured rollout gates. Offline BC acceptance is never deployment approval."""
import numpy as np

REFERENCES=np.array([10.64154052734375,10.868866920471191,12.874789237976074,10.64154052734375,10.868866920471191,12.874789237976074,12.385618209838867,12.385618209838867])
# Explicit measurement allowances, in normalized start-reference units.
MEAN_ALLOWANCE=.02
TAIL_ALLOWANCE=.05
DWELL_ALLOWANCE=.5

def region_seconds(tail,center,radius=1.5):
    """Circular diagnostic windows avoid artificial dwell splits at grid edges."""
    if len(tail)<2:raise ValueError('Trajectory missing')
    t=np.array([r['t'] for r in tail]);dt=np.diff(t)
    if not np.isfinite(dt).all() or (dt<=0).any() or dt.max()>.25:raise ValueError('Trajectory too coarse')
    p=np.array([[r['x'],r['z']] for r in tail])
    if not np.isfinite(p).all():raise ValueError('Invalid positions')
    return float(dt[np.linalg.norm(p[:-1]-np.asarray(center),axis=1)<=radius].sum())

def metrics(rows,reference):
    if not rows:raise ValueError('Missing rollout cohort')
    if any(not np.isfinite(r['seconds']) or r['seconds']<0 for r in rows):raise ValueError('Invalid episode duration')
    capped=np.array([r['seconds'] if r['outcome']=='Goal' else 120. for r in rows])/reference
    return dict(attempts=len(rows),successes=sum(r['outcome']=='Goal' for r in rows),falls=sum(r['outcome']=='Fall' for r in rows),timeouts=sum(r['outcome']=='Timeout' for r in rows),mean_capped=float(capped.mean()),p95_capped=float(np.quantile(capped,.95)))

def cohort_gate(before,after,reference):
    a,b=metrics(before,reference),metrics(after,reference)
    reasons=[]
    if a['attempts']!=b['attempts']:reasons.append('trial_count_mismatch')
    for key in ['falls','timeouts']:
        if b[key]>a[key]:reasons.append(key+'_increased')
    if b['successes']<a['successes']:reasons.append('successes_decreased')
    if b['mean_capped']>a['mean_capped']+MEAN_ALLOWANCE:reasons.append('mean_normalized_time_increased')
    if b['p95_capped']>a['p95_capped']+TAIL_ALLOWANCE:reasons.append('tail_normalized_time_increased')
    return dict(passed=not reasons,reasons=reasons,before=a,after=b)

def rollout_gate(before,after,modes=('fixed','low','high')):
    """Input rows carry mode, seed, spawn. All starts/modes required, never pooled."""
    results=[]
    for mode in modes:
        seeds={101} if mode=='fixed' else {101,202,303,404}
        for spawn in range(1,9):
            a=[r for r in before if r['mode']==mode and r['spawn']==spawn]
            b=[r for r in after if r['mode']==mode and r['spawn']==spawn]
            expected=8*len(seeds)
            if len(a)!=expected or len(b)!=expected or any(sum(r['seed']==s for r in group)!=8 for group in [a,b] for s in seeds):
                results.append(dict(mode=mode,spawn=spawn,passed=False,reasons=['incomplete_prespecified_trials']));continue
            result=cohort_gate(a,b,REFERENCES[spawn-1])
            result.update(mode=mode,spawn=spawn)
            if mode=='fixed' and all('environment' in r for r in a+b):
                aa={r['environment']:r for r in a};bb={r['environment']:r for r in b}
                if len(aa)!=8 or aa.keys()!=bb.keys():result['reasons'].append('unmatched_fixed_trials')
                else:
                    for env,x in aa.items():
                        y=bb[env]
                        if x['outcome']=='Goal' and (y['outcome']!='Goal' or y['seconds']>x['seconds']+max(.5,.02*x['seconds'])):
                            result['reasons'].append('fixed_trial_regressed:'+env)
                result['passed']=not result['reasons']
            results.append(result)
    return dict(passed=all(r['passed'] for r in results),cohorts=results,
        policy={'mean_normalized_allowance':MEAN_ALLOWANCE,'p95_normalized_allowance':TAIL_ALLOWANCE,'no_lost_successes_per_start':True,'no_more_falls_or_timeouts_per_start':True,'all_modes_required':list(modes)},
        scope='Empirical preservation on the specified trials, not a guarantee on unseen trajectories. A failed gate forbids deployment and training extension.')
