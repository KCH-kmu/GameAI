"""New-structure pilot, at most 10,000 accepted transitions; no automatic extension."""
if __name__=='__main__':
    import sys,json,hashlib,os
    from pathlib import Path
    import yaml
    root=Path('Diagnostics/AnchoredRecovery')
    revision_path=root/'TrajectoryReview/validation.json'
    if not revision_path.exists() or not json.loads(revision_path.read_text()).get('ready_for_training',False):
        raise SystemExit('Closed-loop recovery validation is missing or failed; no training started.')
    revision=json.loads(revision_path.read_text())
    for name,digest in revision['source_hashes'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise SystemExit('Stale closed-loop validation: '+name)
    rollout_path=root/'rollout-protection.json'
    if rollout_path.exists() and not json.loads(rollout_path.read_text()).get('passed',False):
        raise SystemExit('Completed pilot failed rollout protection; revise and revalidate before further training.')
    report=json.loads((root/'readiness.json').read_text())
    if not report.get('ready_for_short_training',False):raise SystemExit('Anchored preflight did not pass; no training started.')
    if not json.loads((root/'integration.json').read_text()).get('passed',False):raise SystemExit('Integration check missing.')
    for name,digest in report['source_hashes'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise SystemExit('Stale preflight: '+name)
    if len(sys.argv)<2 or sys.argv[1].startswith('-'):raise SystemExit('Explicit pilot YAML required.')
    config=yaml.safe_load(Path(sys.argv[1]).read_text())
    if any(not 0<int(v['max_steps'])<=10000 for v in config['behaviors'].values()):raise SystemExit('Pilot must be <=10,000 steps.')
    if any(x.startswith('--initialize-from') for x in sys.argv):raise SystemExit('Accepted baseline migration is built in.')
    sys.path.insert(0,str(Path('Diagnostics/FocusedRecovery/deps').resolve()))
    os.environ['MAZE_PROTECTED_LOG']=str(root/'update-log.jsonl')
    from MazeAnchoredRecovery import install
    from MazeExactBudget import install as budget
    import TrainMazeImitation as imitation
    install();budget();imitation.main()
