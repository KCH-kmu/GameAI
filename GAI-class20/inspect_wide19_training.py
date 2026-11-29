import json,statistics,hashlib
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
report={}
for name in ['WideBC19Low','WideBC19Medium']:
 root=Path('results/PushBall_GAIL_'+name)/'PushBall'
 ev=EventAccumulator(str(root)).Reload()
 tags=[t for t in ev.Tags()['scalars'] if 'Pretraining' in t]
 report[name]={t:[{'step':e.step,'value':e.value} for e in ev.Scalars(t)] for t in tags}
Path('TrainingData/WideBC19/training_loss.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
