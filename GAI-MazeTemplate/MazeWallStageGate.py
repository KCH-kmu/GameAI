"""Stage-learning extension: preserve S6, falls and goals; require measured growth."""
def assess(before,after):
    key=lambda r:(r['mode'],r['spawn'],r['slot'],r['seed'])
    a={key(r):r for r in before};b={key(r):r for r in after}
    reasons=[];cohorts=[]
    if a.keys()!=b.keys() or len(a)!=len(before) or len(b)!=len(after):reasons.append('unmatched_or_duplicate_trials')
    for mode in ['fixed','low','high','native']:
        for s in range(1,9):
            aa=[r for r in before if r['mode']==mode and r['spawn']==s];bb=[r for r in after if r['mode']==mode and r['spawn']==s]
            def counts(g):return dict(first=sum(r['highest_stage']>=1 for r in g),inner=sum(r['highest_stage']>=2 for r in g),goals=sum(r['outcome']=='Goal' for r in g),falls=sum(r['outcome']=='Fall' for r in g))
            x,y=counts(aa),counts(bb);cohorts.append(dict(mode=mode,spawn=s,before=x,after=y))
            if len(aa)!=8 or len(bb)!=8:reasons.append(f'incomplete:{mode}:{s}')
            if y['falls']>x['falls']:reasons.append(f'falls_increased:{mode}:{s}')
            if y['goals']<x['goals']:reasons.append(f'goals_decreased:{mode}:{s}')
            if s==6 and (y['first']<x['first'] or y['inner']<x['inner']):reasons.append(f's6_entry_decreased:{mode}')
    for k,r in a.items():
        if k not in b:continue
        if r['outcome']=='Goal' and b[k]['outcome']!='Goal':reasons.append('lost_paired_goal:'+str(k))
        if b[k]['outcome']=='Fall' and r['outcome']!='Fall':reasons.append('new_paired_fall:'+str(k))
    # Any net stage or goal gain at unchanged controlled noise qualifies as growth.
    # Native noise is checked for protection but cannot alone justify more training.
    controlled=[x for x in cohorts if x['mode']!='native']
    gains={k:sum(x['after'][k]-x['before'][k] for x in controlled) for k in ['first','inner','goals']}
    grew=any(v>0 for v in gains.values())
    return dict(preserved=not reasons,growth=grew,extend=not reasons and grew,reasons=reasons,gains=gains,cohorts=cohorts,policy='8 paired trials/start/mode, no new paired fall or lost goal; preserve S6 first+inner entry in every mode; any controlled aggregate stage/goal gain qualifies per user request, with tradeoffs reported. Fall-to-timeout alone is not growth.')
