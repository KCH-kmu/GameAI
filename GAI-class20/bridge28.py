"""One-million continuation, unchanged retention, cooperative stop safeguard."""
from pathlib import Path
from bridge27 import RetainedTrainer
from mlagents.trainers.ppo.optimizer_torch import PPOSettings

class MonitoredTrainer(RetainedTrainer):
    @property
    def should_still_train(self):
        return super().should_still_train and not Path('Diagnostics/Bridge28/STOP_REQUESTED').exists()

def register():
    from mlagents.plugins import all_trainer_types,all_trainer_settings
    all_trainer_types['bridge28ppo']=MonitoredTrainer
    all_trainer_settings['bridge28ppo']=PPOSettings

if __name__=='__main__':
    import sys
    if '--train-bridge28' not in sys.argv:raise SystemExit('Explicit --train-bridge28 required')
    sys.argv.remove('--train-bridge28');register()
    from mlagents.trainers.learn import main
    main()
