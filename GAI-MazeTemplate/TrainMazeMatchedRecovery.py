"""Authorized new-data pilot: exact 10000-transition cap, no automatic extension."""
if __name__=='__main__':
    import sys,json,hashlib,os
    from pathlib import Path
    import yaml
    from MazeShortEscapeGate import require_short_escape_gate
    require_short_escape_gate()
    root=Path('Diagnostics/MatchedTraining')
    tuning=Path('Diagnostics/UpdateTuning/readiness.json')
    if not tuning.exists() or not json.loads(tuning.read_text()).get('ready_for_training',False):
        raise SystemExit('Update cadence/size revision requires fresh rollout validation; no training started.')
    for path,digest in json.loads(tuning.read_text()).get('source_hashes',{}).items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise SystemExit('Stale update revision validation: '+path)
    report=json.loads((root/'readiness.json').read_text())
    if not report.get('ready_for_short_training',False):raise SystemExit('Matched-data preflight/integration/retention gate incomplete; no training started.')
    for path,digest in report['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise SystemExit('Stale matched preflight: '+path)
    if len(sys.argv)<2 or sys.argv[1].startswith('-'):raise SystemExit('Explicit pilot YAML required')
    config=yaml.safe_load(Path(sys.argv[1]).read_text())
    if any(int(v['max_steps'])!=10000 for v in config['behaviors'].values()):raise SystemExit('This pilot requires exactly 10000 steps')
    if any(x.startswith(('--initialize-from','--resume','--force')) for x in sys.argv):raise SystemExit('Fresh protected baseline pilot only')
    if config['torch_settings']['device']!='cpu':raise SystemExit('This preflight certifies CPU initialization only')
    sys.path.insert(0,str(Path('Diagnostics/FocusedRecovery/deps').resolve()))
    os.environ['MAZE_PROTECTED_LOG']=str(root/'update-log.jsonl')
    from MazeMatchedTraining import install
    from MazeExactBudget import install as budget
    import TrainMazeImitation as imitation
    install();budget();imitation.main()
