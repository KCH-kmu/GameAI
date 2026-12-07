import json
from pathlib import Path
import numpy as np,torch
from MazeScopedReplayData import read,save,C
from MazeScopedCorrection import policy,features
from MazeAppliedMovementLoss import applied_movement
torch.set_num_threads(2);R=Path('Diagnostics/FourStagePPO/weakness');ps={}
for i in [0,2,15]:
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05)
    if i:p.actor.load_state_dict(torch.load(f'results/MazeFourStagePPO_02/MazePurePolicy/MazePurePolicy-{i*20000}.pt',weights_only=False)['Policy'])
    ps[i]=p
out=[]
for path in (C/'fourstage-diagnosis/r15').glob('*.json'):
    d=read(path);rr=[r for r in d['rows'] if r['t']>=d['rows'][-1]['t']-30];vec=np.array([r['observations'][1] for r in rr],np.float32);rays=np.array([r['observations'][0] for r in rr],np.float32);assert vec.shape[1]==242 and rays.shape[1]==250
    obs=[torch.tensor(rays),torch.tensor(vec)];pred={}
    for i,p in ps.items():
        _,mean=features(p,obs);pred[i]=applied_movement(mean).numpy()
    logged=np.array([r['applied_movement'] for r in rr]);err=float(np.max(np.abs(pred[15]-logged)))
    rayrows=rays.reshape(-1,50,5);wallseen=(rayrows[:,:,0]>.5).any(1);memorywall=(vec[:,38:62]>.5).any(1)
    pos=np.array([r['position'] for r in rr])[:,[0,2]];dist=np.linalg.norm(np.diff(pos,axis=0),axis=1)
    item=dict(spawn=d['spawn'],slot=d['slot'],outcome=d['outcome'],wall_seen_fraction=float(wallseen.mean()),near_wall_probe_fraction=float(memorywall.mean()),safe_floor_fraction=float((vec[:,6:14]>.5).mean()),mean_action_change_vs_original=float(np.linalg.norm(pred[15]-pred[0],axis=1).mean()),mean_action_change_vs_40k=float(np.linalg.norm(pred[15]-pred[2],axis=1).mean()),prediction_log_max_error=err,last30_path_length=float(dist.sum()),last30_net_displacement=float(np.linalg.norm(pos[-1]-pos[0])),last30_bounds=[pos.min(0).tolist(),pos.max(0).tolist()],mean_action_magnitude=float(np.linalg.norm(logged,axis=1).mean()))
    out.append(item)
    print(json.dumps(item))
replay=[]
for i in [0,2,15]:
    orig={d['slot']:d for d in (read(p) for p in (C/f'fourstage/r{i}').glob('*.json'))}
    for p in (C/f'fourstage-diagnosis/r{i}').glob('*.json'):
        d=read(p);b=orig[d['slot']];assert b['seed']==d['seed'];assert b['rows'][0]['observations']==d['rows'][0]['observations']
        replay.append(dict(round=i,spawn=d['spawn'],slot=d['slot'],old_outcome=b['outcome'],replay_outcome=d['outcome'],old_seconds=b['seconds'],replay_seconds=d['seconds']))
save(R/'sensor-action-audit.json',dict(items=out,replay=replay,training_updates=0,full_sensor_diagnostic_episodes=24,physical_initial_observations_identical=True,same_seed=True,noise=0,note='Counterfactual policy outputs at same recorded states do not establish counterfactual escape success.'))
