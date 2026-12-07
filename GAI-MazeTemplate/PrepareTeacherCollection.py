"""Prepare inference collection only. Never invokes training."""
import json,hashlib
from pathlib import Path
ROOT=Path('Diagnostics/TeacherCollection')
def model(label):
    root='Assets/AIG-Works/MazeProject/Models/'
    if label in ['orbit','oldlate']:return root+'MazeTeacherAudit_'+label+'.onnx'
    if label.startswith('h') and label[1:].isdigit():return root+f'MazeHumanGrowth{int(label[1:])//20}_after.onnx'
    return root+'MazeHumanRepair_'+label+'.onnx'
def prepare():
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'collection-jobs.json').exists():raise RuntimeError('Evidence already exists')
    teachers=json.loads(Path('Diagnostics/TeacherSelection/performance.json').read_text())['teachers'];lookup={(c['spawn'],c['mode']):c['selected']['model'] for c in teachers}
    jobs=[]
    # Separate seed families and episode groups before data are observed.
    for mode in ['native','fixed','high','low']:
      for round in (range(3) if mode!='low' else [2]):
        split='train' if round<2 else 'development'
        run=f'{split}-{mode}-{round}'
        entries=[]
        for slot in range(64):
            spawn=slot%8+1;label=lookup[spawn,mode]
            entries.append(dict(spawn=spawn,label=label,model=model(label),seed=710003+round*10007+slot*100000,mode=mode,case='',repeat=0))
        jobs.append(dict(run=run,split=split,entries=entries))
    (ROOT/'collection-jobs.json').write_text(json.dumps(jobs,indent=2))
    paths={e['model'] for j in jobs for e in j['entries']}
    # Checkpoints/residual parameters plus inference assets are immutable.
    prior=json.loads(Path('Diagnostics/TeacherSelection/action-conflicts.json').read_text())['hashes']
    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths|set(prior)}
    (ROOT/'preservation.json').write_text(json.dumps(hashes,indent=2))
    (ROOT/'protocol.json').write_text(json.dumps(dict(training_steps=0,noise_sigma={'fixed':[0,0],'low':[.00299998559,.00299998443],'high':[.127817571,.130441323],'native':[.336045742,.334872007]},target_train_successes_per_spawn_mode=10,development_min_successes_per_spawn_mode=4,full_observation_shapes=[250,242],reserved_final_states='Excluded; not read as data',future_training={'steps_per_round':20000,'first_review_after_rounds':3,'additional_rounds_after_growth_review':2,'total_if_all_run':100000,'record':['actual_added_steps','checkpoint','per_start_fixed_and_stochastic_success','falls','stage_entry','normalized_arrival'],'authorization':'This collection run authorizes zero training steps'}),indent=2))
    print('Prepared',len(jobs),'jobs',len(jobs)*64,'episodes')
if __name__=='__main__':prepare()
