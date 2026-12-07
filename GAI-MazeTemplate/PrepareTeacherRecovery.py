"""Choose conflict cases by forward predictions; prepare matched physical rollouts."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from PrepareTeacherCollection import ROOT,model
from AuditTeacherCollection import header
from MazeMemoryModel import policy,expand
from MazeLocalRecoveryModel import build,build_rest
from MazeProtectedRecovery import mean_action
torch.set_num_threads(2)
LABELS=['orbit','oldlate','local','late','rest','h40']
def policies():
    out={};base=torch.load('results/MazeHumanGrowth100k/MazePurePolicy/MazePurePolicy-80000.pt',map_location='cpu',weights_only=False)['Policy']
    for label in LABELS:
        if label in ['local','late','rest']:
            data=torch.load(f'Diagnostics/Human80kRepair/{label}-recovery-fit.pt',map_location='cpu',weights_only=False)
            p=(build if label=='local' else build_rest)(base,data)
        else:
            path=f'results/{"MazeOrbitStable_01" if label=="orbit" else "MazeLate_01"}/MazePurePolicy/checkpoint.pt' if label!='h40' else 'results/MazeHumanGrowth100k/MazePurePolicy/MazePurePolicy-40000.pt'
            p=policy();p.actor.load_state_dict(expand(torch.load(path,map_location='cpu',weights_only=False)['Policy']))
        p.actor.eval()
        for v in p.actor.parameters():v.requires_grad_(False)
        out[label]=p
    return out
def prepare():
    if (ROOT/'recovery-jobs.json.status.json').exists() or any((ROOT/('recovery-'+k)).exists() for k in LABELS):raise RuntimeError('Do not overwrite executed cases')
    pol=policies();cases=[]
    # Preserve source environment slot for faithful prefix physics.
    slots=[i for i in range(64) if i%8 in [0,3] or (i%8 in [1,2,4] and i<32) or i in [5,6,7,13]]
    assert len(slots)==32
    for slot in slots:
        s=slot%8+1;dev=slot>=48 or (s in [2,3,5] and slot>=24) or slot==13
        split='development' if dev else 'train'
        roots=[ROOT/'development-native-2'] if dev else [ROOT/'train-native-0',ROOT/'train-native-1']
        candidates=[]
        for root in roots:
            candidates += [(p,header(p)) for p in root.glob('*.json') if header(p)['slot']==slot]
        if not candidates:raise RuntimeError(f'Missing completed source for slot {slot}')
        candidates.sort(key=lambda pd:(pd[1]['outcome']=='Goal',-pd[1]['seconds']))
        path,d=candidates[0];d=json.loads(path.read_text());rows=d['rows'];n=len(rows)
        if any(len(r['observations'])!=2 for r in rows):raise RuntimeError('Incomplete source')
        obs=[torch.tensor(np.array([r['observations'][j] for r in rows]),dtype=torch.float32) for j in range(2)]
        pred=[]
        with torch.no_grad():
            for p in pol.values():
                a=mean_action(p.actor,obs).numpy();a=np.clip(a,-1,1);pred.append(a/np.maximum(1,np.linalg.norm(a,axis=1,keepdims=True)))
        pred=np.array(pred);maxangle=np.zeros(n);maxdistance=np.zeros(n)
        for i in range(len(pred)):
          for j in range(i):
            aa,bb=pred[i],pred[j];na=np.linalg.norm(aa,axis=1);nb=np.linalg.norm(bb,axis=1)
            angle=np.degrees(np.arccos(np.clip((aa*bb).sum(1)/np.maximum(na*nb,1e-9),-1,1)))
            angle[(na<.03)|(nb<.03)]=0
            maxangle=np.maximum(maxangle,angle);maxdistance=np.maximum(maxdistance,np.linalg.norm(aa-bb,axis=1))
        pos=np.array([r['position'] for r in rows]);t=np.array([r['t'] for r in rows]);vel=np.linalg.norm(np.array([r['velocity'] for r in rows])[:,[0,2]],axis=1)
        displacement=np.linalg.norm(pos-np.roll(pos,10,axis=0),axis=1)
        stuck=(displacement<.35)&(vel<.4)
        valid=(t>5)&(t<min(d['seconds']-2.5,105))&(np.linalg.norm(pos[:,[0,2]],axis=1)>3)
        if d['outcome']=='Fall':valid&=t>=max(5,d['seconds']-6)
        score=maxangle/90+maxdistance+stuck*3
        # Prefer the earliest equally informative recovery state, not endless duplicate stalls.
        score-=t*.002;score[~valid]=-1e9
        index=int(np.argmax(score));assert valid[index]
        case_id=f'TC-{split}-S{s}-E{slot}';case_path=ROOT/'recovery-cases'/f'{case_id}.json';case_path.parent.mkdir(exist_ok=True)
        case=dict(case_id=case_id,spawn=s,seed=d['seed'],slot=slot,center=[rows[index]['position'][0],rows[index]['position'][2]],branch_decision=index,branch_seconds=rows[index]['t'],snapshot=rows[index],prefix=rows[:index],source_label=d['label'],noise=d['mode'],reachable_from_spawn=True)
        case_path.write_text(json.dumps(case,separators=(',',':')))
        cases.append(dict(case_id=case_id,path=str(case_path),source_path=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_outcome=d['outcome'],split=split,spawn=s,slot=slot,seed=d['seed'],mode=d['mode'],branch=index,branch_seconds=rows[index]['t'],stuck=bool(stuck[index]),max_angle=float(maxangle[index]),predictions={k:pred[i,index].tolist() for i,k in enumerate(pol)}))
    jobs=[]
    for label in LABELS:
        entries=[dict(skip=True) for _ in range(64)]
        for c in cases:entries[c['slot']]=dict(skip=False,spawn=c['spawn'],label=label,model=model(label),seed=c['seed'],mode=c['mode'],case=c['path'],repeat=0)
        jobs.append(dict(run='recovery-'+label,split='case_manifest',expected=32,entries=entries))
    (ROOT/'recovery-jobs.json').write_text(json.dumps(jobs,indent=2));(ROOT/'recovery-case-manifest.json').write_text(json.dumps(cases,indent=2))
    print('Prepared',len(cases),'independent case groups x',len(LABELS),'teachers; train',sum(c['split']=='train' for c in cases),'development',sum(c['split']=='development' for c in cases))
if __name__=='__main__':prepare()
