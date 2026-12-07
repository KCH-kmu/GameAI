"""Guarded BC recovery phase; PPO updates critic only. Never run by offline audit."""
if __name__ == '__main__':
    import json, sys, hashlib
    from pathlib import Path
    focused_review=Path('Diagnostics/FocusedRecovery/readiness.json')
    if not focused_review.exists() or not json.loads(focused_review.read_text()).get('ready_for_short_training',False):
        raise SystemExit('Focused recovery preflight has not passed. No training started.')
    for name,digest in json.loads(focused_review.read_text())['source_hashes'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise SystemExit('Focused recovery audit is stale: '+name)
    rollout_review=Path('Diagnostics/TrajectoryAudit/protection-review.json')
    if not rollout_review.exists() or not json.loads(rollout_review.read_text()).get('allow_training_extension',False):
        raise SystemExit('Rollout protection review has not passed. No additional training started.')
    report = Path('Diagnostics/JointRecovery/readiness.json')
    if not report.exists() or not json.loads(report.read_text()).get('ready_for_controlled_training',False):
        raise SystemExit('Offline readiness gate has not passed. No training started.')
    integration = Path('Diagnostics/JointRecovery/integration.json')
    if not integration.exists() or not json.loads(integration.read_text()).get('passed',False):
        raise SystemExit('Model integration/export check has not passed.')
    for name,digest in json.loads(report.read_text())['source_hashes'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise SystemExit('Offline audit is stale: '+name)
    if any(x.startswith('--initialize-from') for x in sys.argv):
        raise SystemExit('Baseline migration is built in; --initialize-from would overwrite it.')
    from MazeProtectedRecovery import install
    from MazeExactBudget import install as budget
    import TrainMazeImitation as imitation
    install(); budget(); imitation.main()
