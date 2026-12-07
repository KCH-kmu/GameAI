"""Reward-driven PPO residual proposals, with exact rollback and physical approval.

No updates run on import. Demonstrations are preservation guards, not PPO data.
The normal ML-Agents reward -> GAE -> clipped policy loss path stays intact.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path('Diagnostics/StageRecovery')
PHYSICAL_BINDINGS = {
    'MazeStageTraining.py', 'MazeMatchedTraining.py', 'MazeProtectedRecovery.py',
    'MazeShortEscapeGate.py', 'config/MazeStageRecovery.yaml',
    'Assets/AIG-Works/MazeProject/Scripts/FP_0000000_Agent.cs',
    'Assets/AIG-Works/MazeProject/Scripts/MazeStageReward.cs',
    'Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity',
    'Diagnostics/RecoveryGate/split-manifest.json',
}


def state_digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        v = value.detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


def retention_passed(before, after):
    """Historical MSE diagnostic only; no longer used for candidate acceptance."""
    from MazeProtectedRecovery import MAX_ANCHOR_ERROR
    scores, drift, segments, reference = after
    return bool(torch.isfinite(scores).all() and torch.isfinite(segments).all()
                and np.isfinite(drift) and drift <= MAX_ANCHOR_ERROR
                and (scores <= before[0] + 1e-8).all()
                and (segments <= torch.minimum(before[2], reference) + 1e-8).all())


def legacy_physical_receipt_passed(receipt, parent, candidate):
    """A new candidate needs new paired development AND eight-start evidence."""
    from MazeShortEscapeGate import assess
    if receipt.get('parent_digest') != parent or receipt.get('candidate_digest') != candidate:
        return False
    bindings = receipt.get('source_hashes', {})
    if not PHYSICAL_BINDINGS <= set(bindings): return False
    for name, digest in bindings.items():
        path = Path(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest: return False
    if not receipt.get('same_states_and_noise') or not assess(receipt.get('development_cases', []))['passed']:
        return False
    rows = receipt.get('full_start_comparison', [])
    expected = {(s, m) for s in range(1, 9) for m in ('fixed', 'low', 'high')}
    if len(rows) != 24 or {(r['spawn'], r['mode']) for r in rows} != expected:
        return False
    for r in rows:
        a, b = r['before'], r['after']
        if a['episodes'] < 8 or a['episodes'] != b['episodes']: return False
        if b['goals'] < a['goals'] or b['falls'] > a['falls'] or b['timeouts'] > a['timeouts']: return False
        if a['goals'] and (not np.isfinite(b['normalized_time']) or b['normalized_time'] > a['normalized_time'] + .02): return False
    return True


def bounded_proposal(before, after):
    # Numerical/action-size screen, not evidence of preserved success.
    # MSE may increase; only actual paired rollout outcomes can accept a model.
    scores, drift, segments, _ = after
    return bool(torch.isfinite(scores).all() and torch.isfinite(segments).all()
                and np.isfinite(drift) and drift <= .02)


def physical_receipt_passed(receipt, parent, candidate):
    from MazePerformanceGate import verify_receipt
    return verify_receipt(receipt, parent, candidate)


def guarded_reward_update(original, optimizer, batch, num_sequences):
    """Normal PPO computes a candidate; rejected/unreviewed candidates never persist.

    Both the Adam moments and critic roll back, as well as the actor and RNG.
    BC update is disabled in this mode so there is only one actor mutation path.
    """
    from MazeMatchedTraining import MatchedRecoveryData
    actor = optimizer.policy.actor
    if optimizer.hyperparameters.shared_critic:
        raise ValueError('Stage recovery requires a separate critic')
    if optimizer.bc_module is None:
        raise ValueError('Preservation replay is required')
    if not hasattr(optimizer, 'stage_guard'):
        optimizer.stage_guard = MatchedRecoveryData(actor, optimizer.bc_module.demonstration_buffer)
    guard = optimizer.stage_guard
    before = guard.evaluate_focused(actor)
    actor_state = deepcopy(actor.state_dict())
    critic_state = deepcopy(optimizer.critic.state_dict())
    adam_state = deepcopy(optimizer.optimizer.state_dict())
    rng = torch.get_rng_state()
    parent = state_digest(actor_state)
    committed = False
    try:
        # Unlike critic_only_update, the residual remains trainable here.
        stats = original(optimizer, batch, num_sequences)
        after = guard.evaluate_focused(actor)
        candidate = state_digest(actor.state_dict())
        if candidate == parent or not bounded_proposal(before, after):
            raise RuntimeError('Stage PPO proposal rejected by preservation guard; restored')
        folder = ROOT / 'candidates' / candidate
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({'Policy': actor.state_dict(), 'parent_digest': parent}, folder / 'proposal.pt')
        receipt_path = folder / 'physical.json'
        if not receipt_path.exists() or not physical_receipt_passed(json.loads(receipt_path.read_text()), parent, candidate):
            raise RuntimeError('Stage PPO proposal requires candidate-specific physical validation; restored')
        committed = True
        stats['Stage/Reward Driven Actor Update'] = 1.
        return stats
    finally:
        if not committed:
            actor.load_state_dict(actor_state)
            optimizer.critic.load_state_dict(critic_state)
            optimizer.optimizer.load_state_dict(adam_state)
            optimizer.optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(rng)


def install():
    """Dedicated stage entry point only; existing BC recovery mode is untouched."""
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    from MazeMatchedTraining import install as install_matched
    original = TorchPPOOptimizer.update
    install_matched()
    TorchPPOOptimizer.update = lambda self, batch, num_sequences: guarded_reward_update(original, self, batch, num_sequences)
    from mlagents.trainers.torch_entities.components.bc.module import BCModule
    BCModule.update = lambda self: {}  # Data still loaded for immutable guards.


def require_stage_readiness():
    path = ROOT / 'readiness.json'
    if not path.exists(): raise RuntimeError('Stage preflight missing; no training started')
    report = json.loads(path.read_text())
    if not report.get('ready_for_training', False):
        raise RuntimeError('Stage training is not authorized/validated; no training started')
    required = {'MazeStageTraining.py', 'TrainMazeStageRecovery.py',
                'Assets/AIG-Works/MazeProject/Scripts/MazeStageReward.cs',
                'Assets/AIG-Works/MazeProject/Scripts/FP_0000000_Agent.cs'}
    bindings = report.get('source_hashes', {})
    if not required <= set(bindings): raise RuntimeError('Incomplete stage bindings')
    for name, digest in bindings.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Stale stage validation: ' + name)

