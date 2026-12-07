"""Single authorized, quarantined 10000-transition run. No resume/extension."""
if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    import yaml
    plan=json.loads(Path('Diagnostics/StageRecovery/Pilot10k/authorization.json').read_text())
    if not plan.get('authorized') or plan['max_steps']!=10000:raise SystemExit('No bounded pilot authorization')
    for p,h in plan['source_hashes'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise SystemExit('Stale pilot checks: '+p)
    if len(sys.argv)<2 or sys.argv[1]!='config/MazeStageRecovery.yaml':raise SystemExit('Reviewed config required')
    if '--run-id=MazeStagePilot10k_01' not in sys.argv:raise SystemExit('Only the authorized run ID is allowed')
    if Path('results/MazeStagePilot10k_01').exists():raise SystemExit('Run already exists; no budget replay')
    if any(x.startswith(('--resume','--initialize-from','--force')) for x in sys.argv):raise SystemExit('No restart or extension')
    config=yaml.safe_load(Path(sys.argv[1]).read_text())
    for v in config['behaviors'].values():
        if v['max_steps']!=10000 or v['network_settings']['normalize'] or v['hyperparameters']['shared_critic']:
            raise SystemExit('Invalid pilot config')
    if config['torch_settings']['device']!='cpu':raise SystemExit('CPU required')
    sys.path.insert(0,str(Path('Diagnostics/FocusedRecovery/deps').resolve()))
    import torch
    torch.set_num_threads(2)
    from MazeStagePilot import install
    from MazeExactBudget import install as exact_budget
    install();exact_budget()
    from TrainMazeImitation import main
    main()
