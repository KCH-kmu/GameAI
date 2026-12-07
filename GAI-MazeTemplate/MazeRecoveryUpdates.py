"""Explicit protected-update cadence and action-space measured proposal search."""
import json,os
from pathlib import Path
import numpy as np
import torch
import MazeProtectedRecovery as p

CONFIG=Path('config/MatchedRecoveryUpdates.json')
def settings():
    c=json.loads(CONFIG.read_text())
    if not (1<=c['attempts_per_policy_update']<=2 and 1<=c['max_actor_attempts']<=20):raise ValueError('Update budget exceeds reviewed range')
    if not (0<c['minimum_recovery_rms_change']<=c['target_recovery_rms_change']<=c['maximum_recovery_row_change']<=.01):raise ValueError('Invalid action trust region')
    if not c['proposal_steps'] or any(not np.isfinite(x) or x<=0 for x in c['proposal_steps']):raise ValueError('Invalid proposal steps')
    if c['proposal_steps']!=sorted(set(c['proposal_steps'])) or max(c['proposal_steps'])>2.56:raise ValueError('Unreviewed proposal search')
    if c['stop_actor_on_rejection'] is not True:raise ValueError('Rejection must stop actor updates')
    return c

def adaptive_proposal(params,direction,evaluate,actions,cfg=None):
    """Independent temporary probes from one snapshot; no fitting or committed update.

    Existing loss/segment/anchor limits remain unchanged. Additional lower and
    upper action-space bounds reject ineffective steps and large corrections.
    """
    c=cfg or settings();original=p.flat_parameters(params);before=evaluate()
    scores=before[0];segments=torch.minimum(before[2],before[3]);initial_actions=actions().detach().clone()
    result=dict(accepted=False,attempts=[],before=scores.tolist(),after=scores.tolist(),step=0.,reason='no_meaningful_protected_proposal')
    best=original;best_gain=-float('inf')
    try:
        if not torch.isfinite(direction).all() or direction.norm()<=1e-12:
            result['reason']='no_feasible_direction';return best,result
        for step in c['proposal_steps']:
            candidate=original-step*direction;p.set_parameters(params,candidate)
            now=evaluate();delta=(actions().detach()-initial_actions).norm(dim=1)
            rms=float(delta.square().mean().sqrt());maximum=float(delta.max());gain=float(scores[-2:].mean()-now[0][-2:].mean())
            guard=bool(torch.isfinite(now[0]).all() and torch.isfinite(now[2]).all() and np.isfinite(now[1]) and now[1]<=p.MAX_ANCHOR_ERROR and (now[0]<=scores).all() and (now[2]<=segments+1e-8).all() and (scores[-2:]-now[0][-2:]>1e-8).all())
            meaningful=np.isfinite(rms) and rms>=c['minimum_recovery_rms_change']
            bounded=np.isfinite(maximum) and maximum<=c['maximum_recovery_row_change']
            trial=dict(step=step,guards_passed=guard,meaningful=bool(meaningful),bounded=bool(bounded),recovery_rms_change=rms,recovery_max_change=maximum,anchor_max=float(now[1]),focus_loss_reduction=gain,worst_segment_increase=float((now[2]-segments).max()))
            result['attempts'].append(trial)
            if guard and meaningful and bounded and gain>best_gain:
                best=candidate.clone();best_gain=gain
                result.update(accepted=True,step=step,after=now[0].tolist(),anchor_max=float(now[1]),recovery_rms_change=rms,recovery_max_change=maximum,reason='protected_measurable_action_change',requires_rollout_validation=True)
                if rms>=c['target_recovery_rms_change']:break
        return best,result
    finally:p.set_parameters(params,original)

def scheduled_update(self):
    """Called once per PPO buffer flush; PPO actor itself remains frozen.

    Explicit attempts replace BCModule's implicit epoch/minibatch loop. Counts
    are checkpointed in its existing optimizer param group; no Adam step is used.
    """
    c=settings();state=self.optimizer.param_groups[0]
    if not hasattr(self,'protected_data'):
        from MazeMatchedTraining import MatchedRecoveryData
        self.protected_data=MatchedRecoveryData(self.policy.actor,self.demonstration_buffer)
    data=self.protected_data;actor=self.policy.actor;params=[x for x in actor.parameters() if x.requires_grad]
    losses=[]
    for _ in range(c['attempts_per_policy_update']):
        if state.get('maze_tuned_blocked',False) or state.get('maze_tuned_attempts',0)>=c['max_actor_attempts']:break
        if not getattr(self,'short_escape_gate_validated',False):
            from MazeShortEscapeGate import require_short_escape_gate
            require_short_escape_gate()
            self.short_escape_gate_validated=True
        from MazeFiniteRecovery import finite_proposal
        proposal,result=finite_proposal(data,actor)
        lp=result['direction_rounds'][-1]['linear_program']
        state['maze_tuned_attempts']=int(state.get('maze_tuned_attempts',0))+1
        if result['accepted']:
            p.set_parameters(params,proposal)
            state['maze_tuned_accepted']=int(state.get('maze_tuned_accepted',0))+1
        else:state['maze_tuned_blocked']=True
        self.last_protection_result=result;losses.append(float(np.mean(result['after'])))
        log=Path(os.environ.get('MAZE_PROTECTED_LOG','Diagnostics/UpdateTuning/update-log.jsonl'));log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as f:f.write(json.dumps(dict(environment_step=int(self.policy.get_current_step()),actor_attempt=state['maze_tuned_attempts'],actor_accepted=state.get('maze_tuned_accepted',0),linear_program=lp,**result))+'\n')
    self.has_updated=bool(state.get('maze_tuned_accepted',0))
    return {'Losses/Pretraining Loss':float(np.mean(losses)) if losses else 0.,'Recovery/Actor Attempts':state.get('maze_tuned_attempts',0),'Recovery/Accepted Updates':state.get('maze_tuned_accepted',0),'Recovery/Blocked':float(state.get('maze_tuned_blocked',False))}
