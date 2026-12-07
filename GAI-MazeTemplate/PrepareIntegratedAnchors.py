import json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
ROOT=Path('Diagnostics/IntegratedGrowth');data=defaultdict(list);manifest=[]
for p in sorted(Path('Diagnostics/TeacherCollection/integrated-anchor').glob('*/*.json')):
    d=json.loads(p.read_text())
    if d['outcome']!='Goal':continue
    assert d['seed']==392711+d['slot']*100003 and not d['teacher'] and not d['source_case']
    assert all([len(o) for o in r['observations']]==[250,242] for r in d['rows'])
    take=len(manifest);manifest.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),spawn=d['spawn'],mode=d['mode'],seed=d['seed'],split='train_anchor'))
    for r in d['rows'][2:]:
        # Do not preserve the stalls/noise-assisted escapes inside otherwise successful episodes.
        if np.linalg.norm(np.asarray(r['velocity'])[[0,2]])<=.5:continue
        for k,v in [('rays',r['observations'][0]),('vec',r['observations'][1]),('spawn',d['spawn']),('take',take)]:data[k].append(v)
assert len(list(Path('Diagnostics/TeacherCollection/integrated-anchor').glob('*/*.json')))==192
path=ROOT/'own-success-train-anchors.npz';np.savez_compressed(path,**{k:np.asarray(v,dtype=np.int32 if k in ['spawn','take'] else np.float32) for k,v in data.items()})
(ROOT/'own-success-anchor-manifest.json').write_text(json.dumps(manifest,indent=2))
planpath=ROOT/'plan.json';plan=json.loads(planpath.read_text())
if not (ROOT/'plan-phase1.json').exists():(ROOT/'plan-phase1.json').write_text(json.dumps(plan,indent=2))
plan.update(success_anchor_dataset=str(path),success_anchor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reset_actor_at_round=2,protocol_revision='Own baseline TRAIN successful rollouts anchor factor20, S6factor2; round2 actor resets to preserved initial actor. First20k remain counted as consumed/rejected candidate; critic continues. No validation cases used.')
for p in ['MazeIntegratedDemonstrations.py','TrainMazeIntegrated.py',str(path)]:plan['hashes'][p]=hashlib.sha256(Path(p).read_bytes()).hexdigest()
planpath.write_text(json.dumps(plan,indent=2));print('Added independent baseline success anchors',len(manifest),'episodes',len(data['spawn']),'rows',Counter(m['spawn'] for m in manifest))
