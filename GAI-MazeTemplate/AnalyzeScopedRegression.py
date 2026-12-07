"""Read-only gradients and action replay diagnostics; no optimizer or training."""
import json,hashlib,sys,copy
from pathlib import Path
from collections import Counter
import numpy as np,torch
from MazeScopedCorrection import policy,features
from MazeAppliedMovementLoss import applied_movement
R=Path('Diagnostics/ScopedCauseAnalysis');C=Path('Diagnostics/TeacherCollection');P=Path('Diagnostics/ScopedReplay')
torch.set_num_threads(2)
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    R.mkdir(exist_ok=False);items=[];entries=[dict(skip=True) for _ in range(64)]
    ds=[(p,read(p)) for p in (C/'scoped-replay/eval-r3-normal').glob('*.json')]
    for s in [1,2,3,5]:
        p,d=min([(p,d) for p,d in ds if d['spawn']==s and d['outcome']!='Goal'],key=lambda pd:pd[1]['slot']);rr=d['rows'];cid=f'Cause-S{s}-E{d["slot"]}';cp=R/'cases'/f'{cid}.json'
        save(cp,dict(case_id=cid,spawn=s,seed=d['seed'],slot=d['slot'],center=[rr[0]['position'][0],rr[0]['position'][2]],snapshot=rr[0],prefix=rr+[rr[-1]]*100,noise='fixed',note='Analysis-only replay of failed actions to capture missing sensors; never used for training.'))
        entries[d['slot']]=dict(spawn=s,label='replay',model='Assets/AIG-Works/MazeProject/Models/MazeScopedReplay_r3.onnx',seed=d['seed'],mode='fixed',case=str(cp),repeat=0,compact=False);items.append(dict(spawn=s,slot=d['slot'],path=str(p),sha256=sha(p),case_id=cid))
    save(R/'sources.json',items);save(C/'scoped-cause-replay.json',[dict(run='scoped-cause/replay',expected=4,entries=entries)])
    protected=['Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx','Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity','MazeAppliedMovementLoss.py',str(P/'train.npz')]+[str(P/f'round{i}'/'checkpoint.pt') for i in [1,2,3]]
    save(R/'preservation.json',{p:sha(p) for p in protected});print('Prepared4 diagnostic replays, zero learning')
def cosine(a,b):return float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-30))
def offline():
    a=np.load(P/'train.npz');p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05);original={k:v.clone() for k,v in p.actor.state_dict().items()};mu=p.actor.action_model._continuous_distribution.mu
    for v in mu.correction.parameters():v.requires_grad_(True)
    rng=np.random.default_rng(9087);samples={}
    for s in range(1,9):
      for kind in [0,1]:
        pool=np.flatnonzero((a['spawn']==s)&(a['kind']==kind));w=a['weight'][pool];samples[s,kind]=rng.choice(pool,512,p=w/w.sum())
    stats=[]
    for label in ['initial','round1','round3']:
        state=original if label=='initial' else torch.load(P/label/'checkpoint.pt',weights_only=False)['Policy'];p.actor.load_state_dict(state);changed=[k for k in state if not torch.equal(state[k],original[k])];assert all('.correction.' in k for k in changed)
        gradients={};cells=[]
        for (s,kind),ix in samples.items():
            x=torch.tensor(a['features'][ix]);gate=torch.tensor(a['gate'][ix]);base=torch.tensor(a['base'][ix]);target=torch.tensor(a['action'][ix]);pred=base+gate*.3*torch.tanh(mu.correction(torch.tanh(x)));loss=(applied_movement(pred)-applied_movement(target)).square().mean()
            grads=torch.autograd.grad(loss,list(mu.correction.parameters()));g=torch.cat([v.flatten() for v in grads]);gradients[s,kind]=g
            cells.append(dict(spawn=s,kind=kind,mse=float(loss.detach()),gradient_norm=float(g.norm()),mean_gate=float(gate.mean()),full_gate_fraction=float((gate>.9999).float().mean())))
        normal=sum(gradients[s,0] for s in range(1,9))/8;repair=sum(gradients[s,1] for s in range(1,9))/8
        weighted_normal=normal*18;weighted_repair=repair*.1
        total=weighted_normal+weighted_repair
        stats.append(dict(model=label,changed_tensors=changed,cells=cells,normal_recovery_gradient_cosine=cosine(normal,repair),weighted_normal_gradient_norm=float(weighted_normal.norm()),weighted_recovery_gradient_norm=float(weighted_repair.norm()),recovery_over_normal_gradient_ratio=float(weighted_repair.norm()/weighted_normal.norm().clamp_min(1e-30)),normal_gradient_dot_combined=float(torch.dot(normal,total)),within_spawn=[dict(spawn=s,cosine=cosine(gradients[s,0],gradients[s,1])) for s in range(1,9)]))
    # Action drift on the entire normal TRAIN set, same observations, no rollout claim.
    ix=np.flatnonzero(a['kind']==0);x=torch.tensor(a['features'][ix]);g=torch.tensor(a['gate'][ix]);base=torch.tensor(a['base'][ix]);c0=copy.deepcopy(mu.correction)
    p.actor.load_state_dict(original);c0.load_state_dict(mu.correction.state_dict());p.actor.load_state_dict(torch.load(P/'round3/checkpoint.pt',weights_only=False)['Policy'])
    with torch.no_grad():
        old=applied_movement(base+g*.3*torch.tanh(c0(torch.tanh(x))));new=applied_movement(base+g*.3*torch.tanh(mu.correction(torch.tanh(x))));delta=(new-old).norm(dim=1).numpy()
    drift=[dict(spawn=s,mean=float(delta[a['spawn'][ix]==s].mean()),max=float(delta[a['spawn'][ix]==s].max()),p99=float(np.quantile(delta[a['spawn'][ix]==s],.99)),mean_gate=float(g[a['spawn'][ix]==s].mean())) for s in range(1,9)]
    save(R/'offline.json',dict(optimizer_updates=0,gradient_probe='512 TRAIN samples per spawn/kind; cosine is local evidence, not proof of trajectory causation',gradients=stats,normal_action_drift=drift));print(json.dumps(dict(gradients=[{k:r[k] for k in ['model','normal_recovery_gradient_cosine','recovery_over_normal_gradient_ratio']} for r in stats],drift=drift),indent=2))
def inspect_rows(p,rr):
    gates=[];direct=[];oldmu=p.actor.action_model._continuous_distribution.mu;new=copy.deepcopy(oldmu.correction);state=torch.load(P/'round3/checkpoint.pt',weights_only=False)['Policy'];prefix='action_model._continuous_distribution.mu.correction.';new.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})
    for j in range(0,len(rr),128):
        batch=rr[j:j+128];obs=[torch.tensor(np.array([r['observations'][i] for r in batch]),dtype=torch.float32) for i in [0,1]]
        x,pred0=features(p,obs)
        with torch.no_grad():
            gate=oldmu.gate(x);pred1=oldmu.base(x)/3+gate*.3*torch.tanh(new(torch.tanh(x)));gates.extend(gate.flatten().tolist());direct.extend((applied_movement(pred1)-applied_movement(pred0)).norm(dim=1).tolist())
    return np.array(gates),np.array(direct)
def trajectories():
    p=policy(torch.load('Diagnostics/ScopedCorrection/dense-support.pt',weights_only=False),.05);baselines={read(path)['slot']:(path,read(path)) for path in (C/'scoped-replay/normal-validation').glob('*.json')};reports=[]
    for info in read(R/'sources.json'):
        paths=list((C/'scoped-cause/replay').glob(info['case_id']+'-*.json'));assert len(paths)==1;d=read(paths[0]);source=read(info['path']);rr=d['rows'];orig=source['rows'];n=min(len(rr),len(orig));error=float(np.max(np.abs(np.array([r['position'] for r in rr[:n]])-np.array([r['position'] for r in orig[:n]]))));assert error<.01,(info['spawn'],error)
        basepath,b=baselines[info['slot']];br=b['rows'];gate,dd=inspect_rows(p,rr);bgate,bd=inspect_rows(p,br);n=min(len(rr),len(br));distance=np.linalg.norm(np.array([r['position'] for r in rr[:n]])-np.array([r['position'] for r in br[:n]]),axis=1);gd=np.abs(gate[:n]-bgate[:n])
        first=lambda mask:float(rr[int(np.flatnonzero(mask)[0])]['t']) if mask.any() else None
        pos=np.array([r['position'] for r in rr]);stall=None
        for j in range(20,len(rr)):
            if rr[j]['t']>3 and np.max(np.linalg.norm(pos[j-20:j+1]-pos[j],axis=1))<.1 and np.linalg.norm(rr[j]['action'])>.05:stall=j;break
        audit=dict(spawn=info['spawn'],slot=info['slot'],replay_position_max_error=error,source_outcome=source['outcome'],replay_outcome=d['outcome'],first_position_difference_1cm=first(distance>.01),first_position_difference_10cm=first(distance>.1),first_position_difference_50cm=first(distance>.5),first_gate_difference_over_half=first(gd>.5),mean_gate_on_success_path=float(bgate.mean()),mean_gate_on_failed_path=float(gate.mean()),max_same_state_action_change_on_success_path=float(bd.max()),first_2sec_stall_time=rr[stall]['t'] if stall is not None else None,stall_position=rr[stall]['position'] if stall is not None else None,stall_contacts=dict(Counter(c['name'] for r in rr[max(0,(stall or len(rr))-20):(stall or len(rr))] for c in r['contacts'])),final_position=rr[-1]['position'],trace=str(paths[0]),baseline_trace=str(basepath))
        reports.append(audit)
    save(R/'trajectories.json',reports);print(json.dumps(reports,indent=2))
def final():
    assert all(sha(p)==h for p,h in read(R/'preservation.json').items());o=read(R/'offline.json');tr=read(R/'trajectories.json')
    lines=['보정 범위 고정 후 회귀 원인 분석','추가 학습0/optimizer update0. 기존 검증 후보/미리보기/손실/학습 체크포인트 해시 유지. 진단 replay는 실패행동 재현 및 센서기록에만 사용.',
      '확인: gate와 base는 고정됐지만 기존 성공에 쓰이는 correction의 공유 가중치4개 텐서가 학습됐다. gate가1인 정상상태에서 correction 변경이 그대로 적용된다. gate는 복구 필요 여부 검출기가 아니라 과거 성공 경로의 특징을 구분하는 함수다.',
      '동일 관측에서 보정값이 고정되는 것과 gate함수가 고정되는 것은 다르다. 행동변화→위치/센서변화→gate값변화가 가능하다. 아래 replay는 전후 궤적 및 gate 변화의 상관을 확인하며 gate만의 단독 인과를 증명하지 않는다.',
      '정상20배 가중은 soft penalty다. 정상오차가0에 가까운 출발점에서는 정상 보호 gradient도0에 가까워 복구 gradient의 첫 변경을 막지 못한다. 평균MSE는 개별 코너의 실패 위험을 직접 제한하지 않는다.',
      '', 'TRAIN 관측 고정 시 행동변화: '+json.dumps(o['normal_action_drift'],ensure_ascii=False),
      '정상/복구 gradient: '+json.dumps([{k:x[k] for k in ['model','normal_recovery_gradient_cosine','recovery_over_normal_gradient_ratio']} for x in o['gradients']],ensure_ascii=False)]
    lines+=['','실패 시작점 대표 궤적:']+[json.dumps(x,ensure_ascii=False) for x in tr]
    lines+=['','권장 구조: 현재 scoped 성공정책 전체(본체+기존보정+기존gate)를 동결. 새로운 복구망을 별도 추가하고0출력으로 초기화. 평소 출력=현재성공정책 정확히 유지. 센서/실제변위/속도/접촉/최근행동 이력으로 정체·이탈을 감지할 때만 복구망을 활성화. 시작점번호/정답방향 입력 금지.',
      '복구 활성화 범위는 정상 경로와 그 주변의 작은 변동을 보호영역으로 먼저 제외. 애매한 상태에서는 원정책 유지. 진입/해제 조건을 다르게 두어 경계 왕복 전환 방지. 정상 진행이 회복되면 복구를 끄고 원정책으로 복귀.',
      '데이터: 정상 행동은 재학습 대상보다 보호/오작동 감지 자료로 활용. 복구망은 실제 탈출~정상복귀 구간에 한정. 동일 상태에서 서로 다른 교사 경로를 평균내지 말고 성공 결과와 앞뒤 이력으로 정리.',
      '검증: 무학습0출력 초기화에서 기존주행 동일 확인→정상/근접정상 상태의 복구 오작동0 확인→학습에서 제외한 복구상태 실제 탈출/재정체/골성공 확인→매중간후보 정상8시작점과6번시간 확인. 보호실패 후보는 채택하지 않고 기존후보에서 새 구조 원인을 수정. 모든 미래상태에서 성공보존을 보장하는 것은 아님.']
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');save(R/'summary.json',dict(training_steps=0,optimizer_updates=0,protected_hashes_unchanged=True,offline=o,trajectories=tr));print('Saved analysis report')
if __name__=='__main__':globals()[sys.argv[1]]()
