"""Independent full-direction/speed residual; accepted policy remains entirely frozen.
TRAIN-only support and conflict resolution. No environment changes or automatic deployment.
"""
import sys,json,statistics,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from MazeScopedReplayData import read,save,sha,entries,job,C
from MazeScopedCorrection import policy,features,export_policy
from MazeAppliedMovementLoss import applied_movement
from AuditRecoveryReadiness import nearest
R=Path('Diagnostics/HumanRecoveryFull');D=Path('Diagnostics/HumanRecoveryDataset')
torch.set_num_threads(2)

class FullRecoveryMean(nn.Module):
    def __init__(self,accepted,support):
        super().__init__();self.accepted=accepted;self.in_features=accepted.in_features;self.out_features=2
        self.register_buffer('protect',support['protect']);self.register_buffer('repair',support['repair'])
        self.recovery_head=nn.Sequential(nn.Linear(self.in_features,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,2))
        nn.init.zeros_(self.recovery_head[-1].weight);nn.init.zeros_(self.recovery_head[-1].bias)
    def gate(self,x):
        z=torch.tanh(x);dp=self.accepted.distances(z,self.protect);dr=self.accepted.distances(z,self.repair)
        # Exactly zero within RMS .0005 of protected training states; full by .001.
        protect=torch.clamp((dp-2.5e-7)/7.5e-7,0,1)
        support=torch.clamp(1-dr/.0025,0,1)
        return protect*support
    def forward(self,x):
        # Remove the old +/-0.3 ceiling. Existing action clipping remains in Unity/loss.
        return self.accepted(x)+3*self.gate(x)*self.recovery_head(torch.tanh(x))

def build():
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05)
    p.actor.action_model._continuous_distribution.mu=FullRecoveryMean(p.actor.action_model._continuous_distribution.mu,torch.load(R/'support.pt',weights_only=False))
    for n,v in p.actor.named_parameters():v.requires_grad_('.recovery_head.' in n)
    return p

def prepare():
    R.mkdir(exist_ok=False);(R/'preserved').mkdir()
    paths=['Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx','Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity','Diagnostics/ScopedCorrection/dense-support.pt','Diagnostics/MovementLossAB/after/round3.pt','MazeAppliedMovementLoss.py']
    hashes={p:sha(p) for p in paths}
    for p in paths:shutil.copy2(p,R/'preserved'/Path(p).name)
    for k,v in read(D/'package-hashes.json').items():assert sha(k)==v
    a=dict(np.load(D/'repair-balanced.npz'));prot=np.concatenate([np.load(D/(k+'.npz'))['features'] for k in ['protect-normal','protect-recovery31']]);pz=torch.tanh(torch.tensor(prot));z=torch.tanh(torch.tensor(a['features']))
    # Prototype quantization error <= .00005 per component, well inside protection tube.
    protect=torch.unique(torch.round(pz*10000)/10000,dim=0)
    dp,_=nearest(z,protect);need=np.linalg.norm(applied_movement(torch.tensor(a['base'])).numpy()-a['action'],axis=1)>.02
    possible=(dp>.0011)&need
    manifest=read(D/'manifest.json');human_episodes=np.unique(a['episode'][a['source_kind']==0]);primary=[]
    for case in np.unique(a['case']):
        eps=[e for e in human_episodes if np.any((a['episode']==e)&(a['case']==case))]
        # Whole successful take preference: fewest intentional pauses, then fewest rows.
        def score(ep):
            ix=a['episode']==ep;return (int((np.linalg.norm(a['action'][ix],axis=1)<.01).sum()),int(ix.sum()),int(ep))
        primary.append(min(eps,key=score))
    order=sorted(range(len(z)),key=lambda i:(0 if a['episode'][i] in primary else 1 if a['source_kind'][i]==0 else 2,int(a['episode'][i]),int(a['source_index'][i])))
    # Greedy priority selects actual recorded commands; never averages incompatible actions.
    keep=[];removed=[];zz=z.numpy();acts=a['action']
    for i in order:
        if not possible[i]:removed.append(dict(index=i,reason='protected_or_already_matching'));continue
        if keep:
            ix=np.asarray(keep);close=np.mean((zz[ix]-zz[i])**2,axis=1)<=.0001;bad=close&(np.linalg.norm(acts[ix]-acts[i],axis=1)>.25)
            if bad.any():removed.append(dict(index=i,reason='near_state_action_conflict',preferred=int(ix[np.flatnonzero(bad)[0]])));continue
        keep.append(i)
    ix=np.array(sorted(keep));assert len(ix)>0
    torch.save(dict(protect=protect,repair=z[ix]),R/'support.pt');torch.manual_seed(9121);p=build();mu=p.actor.action_model._continuous_distribution.mu
    with torch.no_grad():g=torch.cat([mu.gate(x) for x in torch.tensor(a['features'][ix]).split(256)]).numpy().flatten();pg=torch.cat([mu.gate(x) for x in torch.tensor(prot).split(256)]).numpy().flatten()
    assert pg.max()==0 and g.min()>.1
    selected={k:v[ix] for k,v in a.items()};selected['gate']=g;selected['original_index']=ix
    w=np.zeros(len(ix))
    for s in range(1,9):
        sm=selected['spawn']==s;assert sm.any();cases=np.unique(selected['case'][sm])
        for c in cases:
            cm=sm&(selected['case']==c);sources=np.unique(selected['source_kind'][cm])
            for source in sources:
                mask=cm&(selected['source_kind']==source);eps=np.unique(selected['episode'][mask])
                for ep in eps:
                    jj=np.flatnonzero(mask&(selected['episode']==ep));w[jj]=1/8/len(cases)/len(sources)/len(eps)/len(jj)
    assert np.isclose(w.sum(),1);selected['weight']=w;np.savez_compressed(R/'train.npz',**selected)
    save(R/'selection.json',dict(primary_human_episodes=list(map(int,primary)),kept_rows=len(ix),kept_human=int((selected['source_kind']==0).sum()),kept_teacher=int((selected['source_kind']==1).sum()),removed=removed,case_count=len(np.unique(selected['case'])),protected_rows=len(prot),protection_centers=len(protect),minimum_training_gate=float(g.min()),protected_max_gate=float(pg.max()),raw_data_unchanged=True,selection_uses_validation=False,feature_rms_conflict=.01,action_conflict=.25))
    save(R/'protocol.json',dict(hashes=hashes,package_hashes=read(D/'package-hashes.json'),samples=20000,normal_rollouts=64,recovery_rollouts=16,noise='fixed',environment_changes=False,final20_used=False,goal_input_unchanged=True,old_policy_frozen=True,training_unit='sampled demonstration pairs',automatic_extension=False,return_scene='Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveryRecording.unity'))
    torch.save(dict(Policy=p.actor.state_dict()),R/'initial.pt');export_policy(p,'Assets/AIG-Works/MazeProject/Models/MazeHumanFull_r0');plans(0)
    print('Selected',len(ix),'rows; human',int((selected['source_kind']==0).sum()),'teacher',int((selected['source_kind']==1).sum()),'protection centers',len(protect),'gate',float(g.min()))

def offline():
    p=build();p.actor.load_state_dict(torch.load(R/'initial.pt',weights_only=False)['Policy']);mu=p.actor.action_model._continuous_distribution.mu;active=0;count=0;maxg=0
    for path in (C/'scoped-replay/normal-validation').glob('*.json'):
        d=read(path)
        for j in range(0,len(d['rows']),256):
            rr=d['rows'][j:j+256];x,_=features(p,[torch.tensor(np.array([r['observations'][k] for r in rr]),dtype=torch.float32) for k in [0,1]])
            with torch.no_grad():g=mu.gate(x)
            active+=int((g>0).sum());count+=len(rr);maxg=max(maxg,float(g.max()))
    a=np.load(R/'train.npz');x=torch.tensor(a['features']);g=torch.tensor(a['gate'][:,None]);target=torch.tensor(a['action']);base=torch.tensor(a['base'])
    # Algebraic representability only: this oracle is not a fitted network or runtime controller.
    oracle=(target-base)/g;err=float((applied_movement(base+g*oracle)-applied_movement(target)).abs().max())
    save(R/'offline.json',dict(normal_validation_rows=count,normal_false_activations=active,max_gate=maxg,all_selected_targets_algebraically_representable=err<1e-6,oracle_action_error=err,oracle_used_for_runtime=False,validation_used_for_fit=False,training_updates=0,passed=active==0 and err<1e-6))
    print('Offline normal activations',active,'/',count,'representability error',err)

def plans(i):
    model=f'Assets/AIG-Works/MazeProject/Models/MazeHumanFull_r{i}.onnx';ee=[dict(skip=True) for _ in range(64)]
    for c in read('Diagnostics/ScopedReplay/cases.json'):
        if c['split']=='validation':ee[c['slot']]=dict(spawn=c['spawn'],seed=c['seed'],model=model,label=f'r{i}',mode='fixed',case=c['path'],repeat=0,compact=True)
    job(f'human-full-eval-{i}.json',[dict(run=f'human-full/r{i}-normal',expected=64,entries=entries(model,f'r{i}',180000001,True)),dict(run=f'human-full/r{i}-recovery',expected=16,entries=ee)])

def train():
    assert read(R/'offline.json')['passed'] and read(R/'r0/evaluation.json')['preservation_passed']
    for path,h in read(R/'protocol.json')['hashes'].items():assert sha(path)==h
    p=build();initial=torch.load(R/'initial.pt',weights_only=False)['Policy'];p.actor.load_state_dict(initial);mu=p.actor.action_model._continuous_distribution.mu
    opt=torch.optim.Adam(mu.recovery_head.parameters(),lr=.0003);a=np.load(R/'train.npz');rng=np.random.default_rng(9122);used=updates=changed=0;losses=[];indices=[];folder=R/'r1';folder.mkdir(exist_ok=False)
    while used<20000:
        ix=rng.choice(len(a['weight']),min(256,20000-used),p=a['weight']);indices.extend(ix.tolist());x=torch.tensor(a['features'][ix]);base=torch.tensor(a['base'][ix]);g=torch.tensor(a['gate'][ix,None]);target=torch.tensor(a['action'][ix]);delta=mu.recovery_head(torch.tanh(x));pred=base+g*delta
        loss=(applied_movement(pred)-applied_movement(target)).square().mean();before=[v.detach().clone() for v in mu.recovery_head.parameters()];opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(mu.recovery_head.parameters(),1.);opt.step();changed+=int(any(not torch.equal(v,b) for v,b in zip(mu.recovery_head.parameters(),before)))
        used+=len(ix);updates+=1;losses.append(float(loss.detach()))
        if used>=10000 and not (folder/'intermediate.pt').exists():torch.save(dict(Policy=p.actor.state_dict(),samples=used),folder/'intermediate.pt')
    final=p.actor.state_dict();diff=[k for k in final if not torch.equal(initial[k],final[k])];assert diff and all('.recovery_head.' in k for k in diff)
    torch.save(dict(Policy=final,optimizer=opt.state_dict(),samples=used),folder/'checkpoint.pt');np.save(folder/'sample-indices.npy',indices)
    with torch.no_grad():
        xx=torch.tensor(a['features']);bb=torch.tensor(a['base']);gg=torch.tensor(a['gate'][:,None]);tt=torch.tensor(a['action']);initial_mse=float((applied_movement(bb)-applied_movement(tt)).square().mean());final_mse=float((applied_movement(bb+gg*mu.recovery_head(torch.tanh(xx)))-applied_movement(tt)).square().mean())
    save(folder/'training.json',dict(samples=used,optimizer_updates=updates,changed_updates=changed,environment_training_steps=0,ppo_updates=0,initial_train_mse=initial_mse,final_train_mse=final_mse,mean_sample_loss=statistics.mean(losses),frozen_policy_unchanged=True,normal_protection_fit_samples=0))
    export_policy(p,'Assets/AIG-Works/MazeProject/Models/MazeHumanFull_r1');plans(1);print('Trained',used,'samples',updates,'updates, MSE',initial_mse,'->',final_mse)

def analyze(i):
    # Reuse identical paired metrics and thresholds, with isolated evidence directories.
    import MazeIsolatedRecovery as audit
    audit.R=R
    original=audit.C
    class Root:
        def __truediv__(self,name):return original/(name.replace(f'isolated/r{i}-',f'human-full/r{i}-'))
    audit.C=Root();audit.analyze(i)

def final():
    p=read(R/'protocol.json');assert all(sha(k)==v for k,v in p['hashes'].items());assert all(sha(k)==v for k,v in p['package_hashes'].items())
    e=read(R/'r1/evaluation.json');t=read(R/'r1/training.json');selection=read(R/'selection.json');save(R/'summary.json',dict(training=t,selection=selection,evaluation=e,original_preserved=True,deployed=False,additional_training=0))
    lines=['사용자 시연 기반 방향·속도 복구망 2만 표본 결과','기존 정책 전체 동결. 복구망 출력의 축별0.3 상한 제거. 센서/원래골/환경/잡음0/120초 조건 유지. 검증 자료 학습 미사용. 임시 체크포인트를 원래 골 보상/종료로 사용하지 않음.',
    f'가까운 특징에서 행동이 충돌하는 행은 대표 성공 궤적 우선으로 격리. 선택{selection["kept_rows"]}행: 사용자{selection["kept_human"]}, 교사{selection["kept_teacher"]}. 원본 데이터 보존. 특징 기반 국소 활성화는 완전한 정체 판정기가 아니다.',
    '보호 TRAIN 정상64회+기존복구31개 관측 주변에서 새 보정0. 학습 전 정상검증 관측0오작동 및0초기화 실제주행 비교. 표현 가능성은 대수적 가능성으로, 학습/물리탈출 성공 보장이 아니다.',
    f'학습{t["samples"]}표본, 실제가중치업데이트{t["changed_updates"]}회. 환경학습/PPO0. 보호 통과:{e["preservation_passed"]}. 모델 자동 교체/추가학습 없음.']
    for group,v in e['groups'].items():
        lines+=['',group,'시작점 | 성공 전후 | 추락 전후 | 보정시간 전후 | 공동성공 시간비']
        for x in v['per_start']:
            a,b=x['before'],x['after'];lines.append(f'{x["spawn"]} | {a["goals"]}/{a["n"]}->{b["goals"]}/{b["n"]} | {a["falls"]}->{b["falls"]} | {a["normalized_arrival"]}->{b["normalized_arrival"]} | {x["paired_time_ratio"]}')
    lines+=['','보호 기준 위반: '+json.dumps(e['violations'],ensure_ascii=False)]
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');print('Saved final report; original preserved')

if __name__=='__main__':
    if sys.argv[1] in ['plans','analyze']:globals()[sys.argv[1]](int(sys.argv[2]))
    else:globals()[sys.argv[1]]()
