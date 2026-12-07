"""Explicit stage PPO entry point. This change does not authorize a training run."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    import yaml
    from MazeStageTraining import require_stage_readiness, install
    require_stage_readiness()
    if len(sys.argv) < 2 or sys.argv[1].startswith('-'):
        raise SystemExit('Explicit stage YAML required')
    config = yaml.safe_load(Path(sys.argv[1]).read_text())
    if any(int(v['max_steps']) != 10000 or v['network_settings']['normalize']
           or v['hyperparameters']['shared_critic'] for v in config['behaviors'].values()):
        raise SystemExit('Only separately validated 10000-step, frozen-normalization stage pilot supported')
    if config['torch_settings']['device'] != 'cpu': raise SystemExit('CPU-only validated rollback')
    if any(x.startswith(('--resume', '--initialize-from', '--force')) for x in sys.argv):
        raise SystemExit('Fresh baseline required')
    sys.path.insert(0, str(Path('Diagnostics/FocusedRecovery/deps').resolve()))
    install()
    from MazeExactBudget import install as exact_budget
    exact_budget()
    from TrainMazeImitation import main
    main()
