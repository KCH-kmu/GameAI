"""Finite-step constraint refinement; all searches restore the caller's policy."""
import numpy as np
import torch
import MazeProtectedRecovery as p
from MazeRecoveryUpdates import adaptive_proposal

def relative_escape_objective(values,labels,reference):
    """Equal episodes, escape:onward 2:1, normalized teacher components.

    Normalizers are frozen baseline values, never candidate-dependent. Teacher
    actions, legacy guards and held-out data are unchanged. This is a BC
    surrogate, not measured physical progress.
    """
    scaled=values/reference.detach().clamp_min(1e-4)
    episodes=[]
    for key in sorted(set(x[:2] for x in labels)):
        phases=[];weights=[]
        for phase in [1,2]:
            ix=[i for i,x in enumerate(labels) if x[:3]==(*key,phase)]
            if not ix:continue
            w=values.new_tensor([1. if labels[i][3]=='speed' else 2. for i in ix])
            phases.append((scaled[ix]*w).sum()/w.sum());weights.append(2. if phase==1 else 1.)
        w=values.new_tensor(weights);episodes.append((torch.stack(phases)*w).sum()/w.sum())
    return torch.stack(episodes).mean()

def objective_values(data,actor):
    values=[]
    for start in [1,4]:
        ix=np.flatnonzero((data.spawn==start)&data.matched)
        terms,labels=data.recovery_terms(actor,ix)
        with torch.no_grad():reference=data.recovery_terms(data.reference,ix)[0]
        objective=relative_escape_objective(terms,labels,reference)
        contact=data.contact_objective(actor,start)
        if contact is not None:
            with torch.no_grad():baseline=data.contact_objective(data.reference,start)
            objective=.5*(objective+contact/baseline.clamp_min(1e-4))
        values.append(objective)
    return torch.stack(values)

def objective_gradients(data,actor):
    params=[v for v in actor.parameters() if v.requires_grad]
    values=objective_values(data,actor)
    return torch.stack([p.flat_gradient(values[i],params,retain_graph=i<len(values)-1).detach() for i in range(len(values))])

def selected_constraint_gradients(data,actor,indices):
    """Gradients of the exact offending constraints at the finite candidate."""
    params=[v for v in actor.parameters() if v.requires_grad];result=[]
    n=len(data.segment_indices)
    extra=[i-n for i in indices if i>=n]
    for i in indices:
        if i<n:
            ix=data.segment_indices[i]
            loss=(data.actions(actor,ix)-data.expert[ix]).square().sum(1).mean()
            result.append(p.flat_gradient(loss,params).detach())
    if extra:
        terms,_=data.recovery_terms(actor,np.flatnonzero(data.focus))
        for j,i in enumerate(extra):result.append(p.flat_gradient(terms[i],params,retain_graph=j<len(extra)-1).detach())
    return torch.stack(result)

def finite_proposal(data,actor,full=None,segments=None,legacy_focus=None,max_rounds=4):
    """No optimizer, no committed update, no protection tolerance changes.

    Add endpoint gradients of violated constraints, then solve again from the
    same original snapshot. Failed candidates are never successive training steps.
    """
    params=[v for v in actor.parameters() if v.requires_grad];original=p.flat_parameters(params)
    initial=data.evaluate_focused(actor);bound=torch.minimum(initial[2],initial[3])
    full=data.gradients(actor,0,count=None) if full is None else full
    legacy_focus=data.focused_gradients(actor) if legacy_focus is None else legacy_focus
    segments=data.segment_gradients(actor) if segments is None else segments
    focus=objective_gradients(data,actor)
    # Preserve legacy scaling of the trust-region grid; normalize only the LP targets.
    balanced=full.clone()
    for i,start in enumerate([1,4]):balanced[start-1]=.5*(full[start-1]+legacy_focus[i])
    constraints=torch.cat([segments,legacy_focus]);rounds=[]
    matched=np.flatnonzero(data.matched)
    with torch.no_grad():before_objective=objective_values(data,actor).detach()
    def actions():
        with torch.no_grad():return data.actions(actor,matched)
    try:
        for iteration in range(max_rounds):
            direction,lp=p.linear_program_recovery_direction(balanced,constraints,focus,guard_fraction=.1)
            proposal,result=adaptive_proposal(params,direction,lambda:data.evaluate_focused(actor),actions)
            entry=dict(round=iteration+1,linear_program=lp,proposal=result);rounds.append(entry)
            if result['accepted']:
                p.set_parameters(params,proposal)
                with torch.no_grad():after=objective_values(data,actor).detach()
                entry['objective_before']=before_objective.tolist();entry['objective_after']=after.tolist()
                if bool((after<before_objective).all()):
                    return proposal,dict(**result,direction_rounds=rounds,relative_objective_before=before_objective.tolist(),relative_objective_after=after.tolist())
                entry['objective_rejected']=True
            p.set_parameters(params,original)
            # Examine the smallest meaningful bounded failed candidate, not the
            # most extreme trial. Its offending gradients shape the next solve.
            trials=[x for x in result['attempts'] if x['meaningful'] and x['bounded'] and not x['guards_passed']]
            if not trials:break
            trial=trials[0];p.set_parameters(params,original-trial['step']*direction)
            measured=data.evaluate_focused(actor)
            bad=torch.where(measured[2]>bound+1e-8)[0].tolist()
            entry['violated_constraints']=bad;entry['endpoint_step']=trial['step']
            if not bad:break
            gradients=selected_constraint_gradients(data,actor,bad)
            constraints=torch.cat([constraints,gradients])
            p.set_parameters(params,original)
        return original,dict(accepted=False,step=0.,before=initial[0].tolist(),after=initial[0].tolist(),reason='no_finite_protected_recovery_direction',direction_rounds=rounds)
    finally:p.set_parameters(params,original)
