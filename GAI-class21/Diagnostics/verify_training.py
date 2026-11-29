"""Short connection/optimizer/export check, never a trained-performance claim.

Run with the existing ML-Agents Python environment, then start Unity with
-executeMethod Class21Setup.PlayTrainingSmoke -class21TrainerSmoke.
"""
from pathlib import Path
import datetime
import json
import os
import subprocess
import sys
import yaml

project = Path(__file__).resolve().parent.parent
os.chdir(project)
Path('Diagnostics/training-smoke.done').unlink(missing_ok=True)
config = yaml.safe_load(Path('config/WallJump.yaml').read_text())
for behavior in config['behaviors'].values():
    behavior['max_steps'] = 512
    behavior['summary_freq'] = 256
    behavior['checkpoint_interval'] = 512
    behavior['hyperparameters']['buffer_size'] = 256
    behavior['hyperparameters']['batch_size'] = 64
Path('Diagnostics/WallJump.smoke.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
run_id = 'ConnectionSmoke_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
args = [sys.executable, '-m', 'mlagents.trainers.learn', 'Diagnostics/WallJump.smoke.yaml',
        '--run-id=' + run_id, '--results-dir=Diagnostics/TrainingSmoke',
        '--timeout-wait=180', '--time-scale=20', '--torch-device=cpu']
with open('Logs/training-smoke.log', 'w', encoding='utf-8') as log:
    completed = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
output = Path('Diagnostics/TrainingSmoke') / run_id
models = [output / (name + '.onnx') for name in ('SmallWallJump', 'BigWallJump')]
passed = completed.returncode == 0 and all(path.exists() for path in models)
report = {'passed': passed, 'exit_code': completed.returncode,
          'purpose': 'Trainer connection, PPO update and two-model ONNX export only; not performance training.',
          'run_id': run_id, 'models': [str(p) for p in models]}
Path('Diagnostics/training-validation.json').write_text(json.dumps(report, indent=2))
if passed:
    Path('Diagnostics/training-smoke.done').write_text(run_id)
print(json.dumps(report, indent=2))
sys.exit(0 if passed else 1)
