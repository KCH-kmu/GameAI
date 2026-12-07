"""Offline-testable joint action residual and protected, balanced BC proposals.

No environment hints, spawn input, action override, or training on import.
The first recovery phase deliberately updates the actor through guarded BC only.
"""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from mlagents.trainers.buffer import BufferKey
from mlagents.trainers.trajectory import ObsUtil
from MazePreparedDemonstrations import SPAWN_KEY, REPAIR_KEY, FOCUS_KEY, PHASE_KEY, FILE_KEY, EPISODE_KEY, ROW_KEY
from MazeRecoveryObjectives import recovery_terms, recovery_objective

BASE_RUN = 'MazeOrbitStable_01'
MAX_ANCHOR_ERROR = .02  # Environment-action L2, cumulative against frozen baseline.

def balanced_recovery_loss(errors,files,phases):
    """Equal episode weight; equal escape (first 2s) and onward-navigation weight.
    Recorded actions remain unchanged. No new reward or runtime guidance.
    """
    episodes=[]
    for file in np.unique(files):
        terms=[errors[(files==file)&(phases==phase)].mean() for phase in [1,2] if ((files==file)&(phases==phase)).any()]
        if terms:episodes.append(torch.stack(terms).mean())
    if not episodes:raise ValueError('Missing focused recovery phases')
    return torch.stack(episodes).mean()

class JointResidualMean(nn.Linear):
    def __init__(self, base):
        super().__init__(base.in_features, base.out_features)
        with torch.no_grad():
            self.weight.copy_(base.weight); self.bias.copy_(base.bias)
        self.recovery_head = nn.Sequential(nn.Linear(base.in_features, 64), nn.Tanh(), nn.Linear(64, 2))
        nn.init.zeros_(self.recovery_head[-1].weight)
        nn.init.zeros_(self.recovery_head[-1].bias)

    def forward(self, x):
        # Unbounded 2D residual avoids the previous fixed-speed/angle bottleneck.
        # ML-Agents' existing export clamp and Unity magnitude clamp are unchanged.
        return nn.functional.linear(x, self.weight, self.bias) + 3 * self.recovery_head(x)

def add_joint_head(actor):
    d = actor.action_model._continuous_distribution
    d.mu = JointResidualMean(d.mu)
    for name, p in actor.named_parameters():
        p.requires_grad_('.recovery_head.' in name)

def mean_action(actor, obs):
    model = actor.action_model
    previous = model._deterministic
    model._deterministic = True
    try:
        return actor.get_action_and_stats(obs, sequence_length=1)[0].continuous_tensor / 3
    finally:
        model._deterministic = previous

def project_common_descent(gradients, max_sweeps=256):
    """Project balanced mean into g_s dot d >= 0 for every start.

    A failed/degenerate projection returns zero, never an unverified direction.
    Subtract d for descent. Projection is performed in float64 for stability.
    """
    g = gradients.double()
    norm = g.norm(dim=1)
    unit = g / norm[:, None].clamp_min(1e-20)
    d = g.mean(0)
    for _ in range(max_sweeps):
        for row in unit:
            dot = row @ d
            if dot < 0:
                d = d - dot * row
        if (unit @ d).min() >= -1e-12:
            break
    d = d.to(gradients.dtype)
    if not torch.isfinite(d).all() or (gradients @ d).min() < -1e-9:
        return torch.zeros_like(d)
    return d

def flat_gradient(loss, params, retain_graph=False):
    return torch.cat([v.reshape(-1) for v in torch.autograd.grad(loss, params, retain_graph=retain_graph)])

def constrained_recovery_direction(balanced,segments,focus,max_sweeps=256):
    """Keep the equal-start objective; segment count must not reweight starts."""
    constraints=torch.cat([balanced,segments,focus]).double()
    unit=constraints/constraints.norm(dim=1,keepdim=True).clamp_min(1e-20)
    d=balanced.double().mean(0)
    for _ in range(max_sweeps):
        for g in unit:
            dot=g@d
            if dot<0:d=d-dot*g
        if (unit@d).min()>=-1e-12:break
    d=d.to(balanced.dtype)
    if not torch.isfinite(d).all() or (constraints@d.double()).min()<-1e-9:
        return torch.zeros_like(d)
    return d

def linear_program_recovery_direction(balanced,segments,focus,guard_fraction=0.):
    """Independent bounded feasibility check, maximizing both recovery descents.
    This is a parameter-space direction search, not a model update or optimizer step.
    Nonlinear forward checks are still mandatory after solving the linear model.
    """
    from scipy.optimize import linprog
    constraints=torch.cat([balanced,segments,focus]).detach().double().cpu().numpy()
    active=np.flatnonzero(np.max(np.abs(constraints),axis=0)>1e-14)
    if not len(active):return torch.zeros_like(balanced[0]),{'success':False,'reason':'No active gradient coordinates'}
    g=constraints[:,active];g=g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-20)
    f=g[-len(focus):]
    guard=np.where(np.linalg.norm(g,axis=1)>0,guard_fraction,0.)
    matrix=np.vstack([np.column_stack([-g,guard]),np.column_stack([-f,np.ones(len(f))])])
    objective=np.zeros(len(active)+1);objective[-1]=-1
    result=linprog(objective,A_ub=matrix,b_ub=np.zeros(len(matrix)),bounds=[(-1,1)]*len(active)+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    info={'success':bool(result.success),'message':str(result.message),'active_coordinates':len(active),'normalized_focus_margin':float(result.x[-1]) if result.success else None}
    info['individual_focus_maxima']=[]
    for target in f:
        separate=linprog(-target,A_ub=-g,b_ub=np.zeros(len(g)),bounds=[(-1,1)]*len(active),method='highs')
        info['individual_focus_maxima'].append(float(-separate.fun) if separate.success else None)
    d=np.zeros(constraints.shape[1])
    if result.success and result.x[-1]>1e-8:d[active]=result.x[:-1]
    direction=torch.as_tensor(d,dtype=balanced.dtype,device=balanced.device)
    direction=direction/direction.norm().clamp_min(1e-20)*balanced.mean(0).norm()
    info['minimum_float32_constraint_dot']=float((torch.cat([balanced,segments,focus])@direction).min())
    info['guard_fraction']=guard_fraction
    if (torch.cat([balanced,segments,focus])@direction).min()<-1e-9:direction.zero_();info['rejected_numerical_constraint_violation']=True
    return direction,info

def flat_parameters(params):
    return torch.cat([p.detach().reshape(-1) for p in params]).clone()

def set_parameters(params, values):
    offset = 0
    with torch.no_grad():
        for p in params:
            n = p.numel(); p.copy_(values[offset:offset+n].view_as(p)); offset += n
    assert offset == values.numel()

def protected_proposal(params, direction, evaluate, initial_step=.01, max_backtracks=16):
    """Temporary forward-only parameter probes; always restore caller parameters.

    evaluate -> per-start expert MSE and maximum per-row cumulative anchor drift.
    No optimizer step. Caller may commit returned vector only during future training.
    """
    original = flat_parameters(params)
    initial = evaluate()
    before = initial[0]
    segment_before = initial[2] if len(initial)>2 else None
    if len(initial)>3:
        segment_before=torch.minimum(segment_before,initial[3])
    result = {'accepted': False, 'step': 0., 'before': before.tolist(), 'after': before.tolist(), 'anchor_max': 0.}
    result['attempts']=[]
    try:
        if direction.norm() <= 1e-12:
            return original, result
        for n in range(max_backtracks):
            step = initial_step * .5 ** n
            candidate = original - step * direction
            set_parameters(params, candidate)
            measured = evaluate()
            after, anchor = measured[:2]
            segment_after = measured[2] if len(measured)>2 else None
            segments_ok = segment_before is None or (segment_after is not None and bool(torch.isfinite(segment_after).all()) and bool((segment_after<=segment_before+1e-8).all()))
            result['attempts'].append({'step':step,'mean_reduction':float(before.mean()-after.mean()),'worst_start_increase':float((after-before).max()),'anchor_max':float(anchor),'segments_ok':segments_ok,'worst_segment_increase':float((segment_after-segment_before).max()) if segment_before is not None and segment_after is not None else None})
            if (torch.isfinite(after).all() and np.isfinite(anchor) and anchor <= MAX_ANCHOR_ERROR
                    and bool((after <= before).all()) and segments_ok
                    and float(before.mean() - after.mean()) > 1e-8):
                result.update(accepted=True, step=step, after=after.tolist(), anchor_max=anchor,requires_rollout_validation=True)
                return candidate, result
        return original, result
    finally:
        set_parameters(params, original)

class RecoveryData:
    def __init__(self, actor, buffer):
        device = next(actor.parameters()).device
        self.obs = [torch.as_tensor(np.asarray(buffer[ObsUtil.get_name_at(i)]), dtype=torch.float32, device=device) for i in range(2)]
        self.expert = torch.as_tensor(np.asarray(buffer[BufferKey.CONTINUOUS_ACTION]), dtype=torch.float32, device=device)
        self.spawn = np.asarray(buffer[SPAWN_KEY])
        self.repair = np.asarray(buffer[REPAIR_KEY]) > 0
        self.focus = np.asarray(buffer[FOCUS_KEY]) > 0
        self.phase = np.asarray(buffer[PHASE_KEY])
        self.file = np.asarray(buffer[FILE_KEY])
        self.episode = np.asarray(buffer[EPISODE_KEY])
        self.source_row = np.asarray(buffer[ROW_KEY])
        self.anchor = np.flatnonzero(~self.repair)
        if any(not ((self.spawn == s) & self.repair).any() or not ((self.spawn == s) & ~self.repair).any() for s in range(1,9)):
            raise ValueError('All eight starts require expert and retention records')
        self.reference = deepcopy(actor).requires_grad_(False)
        # Reference is the original accepted policy, even after resume.
        mean=self.reference.action_model._continuous_distribution.mu
        if hasattr(mean,'reset_reference'):mean.reset_reference()
        else:
            last = mean.recovery_head[-1]
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        with torch.no_grad():
            self.anchor_actions = self.actions(self.reference, self.anchor)

    def actions(self, actor, indices):
        return torch.cat([mean_action(actor, [o[indices[i:i+512]] for o in self.obs]) for i in range(0,len(indices),512)])

    def gradients(self, actor, seed, count=256):
        params = [p for p in actor.parameters() if p.requires_grad]
        rng = np.random.default_rng(seed); grads = []
        for s in range(1,9):
            pool = np.flatnonzero((self.spawn == s) & self.repair)
            ix = pool if count is None else rng.choice(pool, min(count,len(pool)), replace=False)
            loss = (self.actions(actor,ix)-self.expert[ix]).square().sum(1).mean()
            grads.append(flat_gradient(loss,params).detach())
        return torch.stack(grads)

    def focused_gradients(self,actor):
        params=[p for p in actor.parameters() if p.requires_grad];gradients=[]
        for s in [1,4]:
            ix=np.flatnonzero((self.spawn==s)&self.focus)
            if not len(ix):raise ValueError('Both starts 1 and 4 require validated local recovery')
            values,labels=self.recovery_terms(actor,ix)
            gradients.append(flat_gradient(recovery_objective(values,labels),params).detach())
        return torch.stack(gradients)

    def recovery_terms(self,actor,ix):
        return recovery_terms(self.actions(actor,ix),self.expert[ix],self.file[ix],self.episode[ix],self.source_row[ix],self.phase[ix])

    def segment_gradients(self,actor):
        """All local protection gradients, for preflight/active-constraint projection."""
        if not hasattr(self,'segment_indices'):self.evaluate_segments(actor)
        params=[p for p in actor.parameters() if p.requires_grad];result=[]
        for ix in self.segment_indices:
            loss=(self.actions(actor,ix)-self.expert[ix]).square().sum(1).mean()
            result.append(flat_gradient(loss,params).detach())
        # Independent phase/component constraints; no escape/onward compensation.
        ix=np.flatnonzero(self.focus)
        values,_=self.recovery_terms(actor,ix)
        for i in range(len(values)):
            result.append(flat_gradient(values[i],params,retain_graph=i<len(values)-1).detach())
        return torch.stack(result)

    @torch.no_grad()
    def evaluate(self, actor):
        losses = []
        for s in range(1,9):
            ix = np.flatnonzero((self.spawn == s) & self.repair)
            losses.append((self.actions(actor,ix)-self.expert[ix]).square().sum(1).mean())
        drift = (self.actions(actor,self.anchor)-self.anchor_actions).norm(dim=1).max()
        return torch.stack(losses).cpu(), float(drift)

    @torch.no_grad()
    def evaluate_segments(self, actor):
        """Prevent spatial/speed subgroups from hiding behind per-start averages.

        Group keys are training diagnostics only, never policy inputs. Each group
        combines start, 2m X/Z cell, and moving/stationary (<0.3m/s) state.
        This surrogate still cannot establish rollout success or arrival times.
        """
        losses,drift=self.evaluate(actor)
        indices=np.flatnonzero(self.repair)
        if not hasattr(self,'segment_indices'):
            vector=self.obs[1].detach().cpu().numpy()
            cells=np.floor(vector[:,2:4]*30/2).astype(int)
            slow=np.linalg.norm(vector[:,4:6]*6,axis=1)<.3
            groups={}
            for i in indices:groups.setdefault((int(self.spawn[i]),int(cells[i,0]),int(cells[i,1]),bool(slow[i])),[]).append(i)
            self.segment_indices=[np.asarray(v) for v in groups.values()]
        errors=(self.actions(actor,np.arange(len(self.spawn)))-self.expert).square().sum(1)
        segments=torch.stack([errors[ix].mean() for ix in self.segment_indices]).cpu()
        if not hasattr(self,'reference_segments'):
            reference_errors=(self.actions(self.reference,np.arange(len(self.spawn)))-self.expert).square().sum(1)
            self.reference_segments=torch.stack([reference_errors[ix].mean() for ix in self.segment_indices]).cpu()
        return losses,drift,segments,self.reference_segments

    @torch.no_grad()
    def evaluate_focused(self,actor):
        losses,drift,segments,reference=self.evaluate_segments(actor)
        extra=[]
        for s in [1,4]:
            ix=np.flatnonzero((self.spawn==s)&self.focus)
            if not len(ix):raise ValueError('Missing focused recovery records')
            values,labels=self.recovery_terms(actor,ix)
            extra.append(recovery_objective(values,labels))
        ix=np.flatnonzero(self.focus)
        terms,_=self.recovery_terms(actor,ix)
        if not hasattr(self,'reference_recovery_terms'):
            self.reference_recovery_terms=self.recovery_terms(self.reference,ix)[0].cpu()
        return torch.cat([losses,torch.stack(extra).cpu()]),drift,torch.cat([segments,terms.cpu()]),torch.cat([reference,self.reference_recovery_terms])

def recovery_update(self, batch, n_sequences):
    # Each call uses all eight starts, irrespective of the caller's shuffled mini-batch.
    if not hasattr(self, 'protected_data'):
        self.protected_data = RecoveryData(self.policy.actor,self.demonstration_buffer)
        self.protected_calls = int(self.optimizer.param_groups[0].get('maze_protected_calls',0))
    actor = self.policy.actor; data = self.protected_data
    params = [p for p in actor.parameters() if p.requires_grad]
    gradients = data.gradients(actor, 83000+self.protected_calls)
    full_gradients = data.gradients(actor, 0, count=None)
    focus_gradients=data.focused_gradients(actor)
    # Equal contribution per start; split 1/4's objectives between legacy and
    # phase-balanced local recovery. Add local constraints before proposing.
    balanced=full_gradients.clone()
    for i,s in enumerate([1,4]):balanced[s-1]=.5*(balanced[s-1]+focus_gradients[i])
    direction = constrained_recovery_direction(balanced,data.segment_gradients(actor),focus_gradients)
    proposal, result = protected_proposal(params,direction,lambda:data.evaluate_focused(actor))
    # This is the ONLY actor mutation route during the guarded recovery stage.
    if result['accepted']:
        set_parameters(params,proposal)
    self.protected_calls += 1
    self.optimizer.param_groups[0]['maze_protected_calls'] = self.protected_calls
    self.last_protection_result = result
    import json,os
    from pathlib import Path
    log = Path(os.environ.get('MAZE_PROTECTED_LOG','Diagnostics/JointRecovery/update-log.jsonl'))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(call=self.protected_calls,environment_step=int(self.policy.get_current_step()),**result))+'\n')
    return {'loss': float(np.mean(result['after']))}

def critic_only_update(original, optimizer, *args, **kwargs):
    if optimizer.hyperparameters.shared_critic:
        raise ValueError('Protected recovery requires a separate critic')
    params = list(optimizer.policy.actor.parameters())
    flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False); p.grad = None
        return original(optimizer,*args,**kwargs)
    finally:
        for p, flag in zip(params,flags): p.requires_grad_(flag)

def install():
    import TrainMazeImitation as imitation
    from MazePreparedDemonstrations import prepared_demo_to_buffer
    from mlagents.trainers.ppo.trainer import PPOTrainer
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    original_create = PPOTrainer.create_policy
    def create(self,*args,**kwargs):
        if self.trainer_settings.init_path:
            raise ValueError('Use built-in baseline migration; external init_path is unsupported')
        policy = original_create(self,*args,**kwargs)
        # Use the accepted checkpoint, not one of the rejected speed/turn candidates.
        state = torch.load(f'results/{BASE_RUN}/MazePurePolicy/checkpoint.pt',weights_only=False)['Policy']
        policy.actor.load_state_dict(state,strict=True)
        add_joint_head(policy.actor)
        return policy
    PPOTrainer.create_policy = create
    original_update = TorchPPOOptimizer.update
    TorchPPOOptimizer.update = lambda self,*a,**kw:critic_only_update(original_update,self,*a,**kw)
    imitation._original_update_batch = recovery_update
    imitation.bc_module.demo_to_buffer = prepared_demo_to_buffer
