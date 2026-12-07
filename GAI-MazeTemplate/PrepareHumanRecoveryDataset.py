"""Package human recovery segments and existing TRAIN roles. Never trains a model."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
from MazeScopedReplayData import read,save,sha
from MazeIsolatedRecovery import build
from MazeScopedCorrection import features
from MazeAppliedMovementLoss import applied_movement
from AuditRecoveryReadiness import feasible,nearest
torch.set_num_threads(2)
R=Path('Diagnostics/HumanRecoveryDataset')

def main():
    R.mkdir(exist_ok=False)
    protected={str(p):sha(p) for p in [Path('Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx'),Path('Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity'),Path('Diagnostics/IsolatedRecovery/train.npz')]}
    sources=Path('Demonstrations/HumanRecoverySegments/training');manifest=[];rejected=[];quality=[];records=[];source_hashes={}
    allowed={x['case_id'] for x in read('Diagnostics/RecoveryReadiness/repair17-manifest.json')}
    assert not [p for p in sources.glob('*.frames.jsonl') if not p.with_name(p.name.replace('.frames.jsonl','.summary.json')).exists()],'Recording incomplete'
    for path in sorted(sources.glob('*.summary.json')):
        s=read(path);fp=path.parent/s['frames_file'];source_hashes[str(path)]=sha(path);source_hashes[str(fp)]=sha(fp)
        if not s.get('training_eligible') or s.get('source')!='human_keyboard' or s.get('outcome')!='RecoveryCheckpoint':rejected.append(dict(path=str(path),outcome=s.get('outcome'),reason='not_successful_human_recovery'));continue
        lines=[json.loads(l) for l in fp.read_text().splitlines()];h=lines[0];steps=[x for x in lines if x['type']=='step'];terminal=lines[-1]
        reasons=[]
        if s['case_id'] not in allowed or h['case_id']!=s['case_id']:reasons.append('case_not_in_training17')
        if terminal.get('type')!='terminal' or terminal.get('summary')!=s or len(steps)!=s['frames']:reasons.append('incomplete_take')
        if h.get('goal_observation')!='original_maze_goal_unchanged' or h.get('checkpoint_is_policy_input')!=False or s['value_terminal_for_original_task']!=False:reasons.append('wrong_goal_semantics')
        for i,row in enumerate(steps):
            if row['index']!=i or [len(x) for x in row['observations']]!=[250,242]:reasons.append('shape_or_alignment');break
            vals=np.concatenate([*map(np.asarray,row['observations']),np.asarray(row['action']),np.asarray(row['position'])]);
            if not np.isfinite(vals).all() or np.linalg.norm(row['action'])>1.00001:reasons.append('invalid_values');break
            if i and not row['t']>steps[i-1]['t']:reasons.append('nonmonotonic_time');break
            expected=(np.array(h['original_goal_local'])-np.array(row['position']))[[0,2]]/60
            if np.max(abs(np.array(row['observations'][1][:2])-expected))>1e-4:reasons.append('goal_observation_mismatch');break
            if not np.allclose(row['action'],row['applied_movement'],atol=1e-6):reasons.append('action_mismatch');break
        moving=[i for i,r in enumerate(steps) if np.linalg.norm(r['action'])>.01]
        if not moving:reasons.append('no_motion')
        if reasons:rejected.append(dict(path=str(path),reason=sorted(set(reasons))));continue
        # Remove keyboard reaction-time idling; retain intentional pauses within movement.
        first,last=moving[0],moving[-1];rr=steps[first:last+1]
        start_error=float(np.linalg.norm(np.array(steps[0]['position'])-np.array(h['scenario']['start'])))
        end_distance=float(np.linalg.norm((np.array(steps[-1]['position'])-np.array(h['scenario']['checkpoint']))[[0,2]]))
        if start_error>.15 or end_distance>1.1:rejected.append(dict(path=str(path),reason='start_or_endpoint_mismatch',start_error=start_error,end_distance=end_distance));continue
        item=dict(path=str(fp),summary=str(path),sha256=sha(fp),case_id=s['case_id'],spawn=s['spawn'],source='human',role='repair',take=s['take_id'],original_rows=len(steps),kept_rows=len(rr),trimmed_leading=first,trimmed_trailing=len(steps)-1-last,success='RecoveryCheckpoint',global_goal_success=False,terminal_value_mask=0,goal_reward_label=None,exact_failure_replay=False)
        manifest.append(item);records.append((item,rr));quality.append(dict(take=s['take_id'],start_error=start_error,last_recorded_checkpoint_distance=end_distance))
    assert len(set(m['case_id'] for m in manifest))==17,'Missing usable human cases'
    for role,file in [('protect-recovery31','protect31-manifest.json'),('repair-teacher17','repair17-manifest.json')]:
        for info in read('Diagnostics/RecoveryReadiness/'+file):
            assert sha(info['path'])==info['sha256'];d=read(info['path']);rr=[r for r in d['rows'] if r['phase']=='model_recovery'];m=dict(path=info['path'],sha256=info['sha256'],case_id=info['case_id'],spawn=info['spawn'],source='accepted' if role.startswith('protect') else 'teacher',role=role,take=d['case_id'],kept_rows=len(rr));manifest.append(m);records.append((m,rr))
    for path in sorted(Path('Diagnostics/TeacherCollection/scoped-replay/normal-train').glob('*.json')):
        d=read(path);assert d['outcome']=='Goal';rr=d['rows'][2:];m=dict(path=str(path),sha256=sha(path),case_id=d['case_id'],spawn=d['spawn'],source='accepted',role='protect-normal',take=d['case_id'],kept_rows=len(rr));manifest.append(m);records.append((m,rr))
    p=build();p.actor.load_state_dict(torch.load('Diagnostics/IsolatedRecovery/initial.pt',weights_only=False)['Policy']);mu=p.actor.action_model._continuous_distribution.mu
    groups={};case_names=sorted(allowed)
    for episode,(m,rr) in enumerate(records):
        group='repair-human' if m['source']=='human' else m['role'];store=groups.setdefault(group,{k:[] for k in ['rays','vec','action','features','base','gate','spawn','case','episode','source_index']})
        for j in range(0,len(rr),256):
            batch=rr[j:j+256];obs=[torch.tensor(np.array([r['observations'][k] for r in batch]),dtype=torch.float32) for k in [0,1]];x,base=features(p,obs)
            with torch.no_grad():g=mu.gate(x)
            for k,v in [('rays',obs[0].numpy()),('vec',obs[1].numpy()),('action',np.array([r['action'] for r in batch])),('features',x.numpy()),('base',base.numpy()),('gate',g.numpy().flatten()),('spawn',np.full(len(batch),m['spawn'])),('case',np.full(len(batch),case_names.index(m['case_id']) if m['case_id'] in case_names else -1)),('episode',np.full(len(batch),episode)),('source_index',np.array([r.get('index',r.get('decision',0)) for r in batch]))]:store[k].append(v)
    arrays={group:{k:np.concatenate(v).astype(np.int32 if k in ['spawn','case','episode','source_index'] else np.float32) for k,v in data.items()} for group,data in groups.items()}
    for group,a in arrays.items():np.savez_compressed(R/(group+'.npz'),**a)
    human=arrays['repair-human'];teacher=arrays['repair-teacher17'];combined={k:np.concatenate([human[k],teacher[k]]) for k in human};combined['source_kind']=np.concatenate([np.zeros(len(human['spawn']),dtype=np.int32),np.ones(len(teacher['spawn']),dtype=np.int32)])
    w=np.zeros(len(combined['spawn']));
    for spawn in range(1,9):
        sm=combined['spawn']==spawn;cases=np.unique(combined['case'][sm])
        for case in cases:
            for source in [0,1]:
                cm=sm&(combined['case']==case)&(combined['source_kind']==source);episodes=np.unique(combined['episode'][cm])
                for ep in episodes:
                    ix=np.flatnonzero(cm&(combined['episode']==ep));w[ix]=1/8/len(cases)/2/len(episodes)/len(ix)
    assert np.isclose(w.sum(),1);combined['weight']=w;combined['imitation_only']=np.ones(len(w),dtype=bool);np.savez_compressed(R/'repair-balanced.npz',**combined)
    z=torch.tanh(torch.tensor(human['features']));protection=np.concatenate([arrays[k]['features'] for k in ['protect-normal','protect-recovery31']]);pa=np.concatenate([arrays[k]['action'] for k in ['protect-normal','protect-recovery31']]);dist,ix=nearest(z,torch.tanh(torch.tensor(protection)));delta=np.linalg.norm(human['action']-pa[ix],axis=1)
    dh,ih=nearest(z,z,human['episode'],human['episode']);da=np.linalg.norm(human['action']-human['action'][ih],axis=1)
    target=applied_movement(torch.tensor(human['action'])).numpy();f=feasible(human['base'],human['gate'],target);full=feasible(human['base'],np.ones(len(f)),target)
    coverage=[];old=np.load('Diagnostics/IsolatedRecovery/train.npz');oldz=torch.tanh(torch.tensor(old['features']))
    for case in read('Diagnostics/RecoveryReadiness/failure-coverage.json'):
        d=read(case['failure_source']);row=next(r for r in d['rows'] if r['decision']==case['decision']);x,_=features(p,[torch.tensor(np.array([row['observations'][k]]),dtype=torch.float32) for k in [0,1]]);dd,_=nearest(torch.tanh(x),z);coverage.append(dict(case_id=case['case_id'],before=case['nearest_all_existing_train_feature_rms'],human_nearest=float(dd[0]),combined_nearest=min(float(dd[0]),case['nearest_all_existing_train_feature_rms'])))
    save(R/'coverage.json',coverage)
    conflicts={name:[dict(feature_rms=t,action_difference=.25,rows=int(((d<=t)&(a>.25)).sum())) for t in [.005,.01,.02]] for name,d,a in [('human_vs_protection',dist,delta),('human_vs_other_take',dh,da)]}
    examples=[]
    for i in np.flatnonzero((dh<=.01)&(da>.25))[:20]:examples.append(dict(episode=int(human['episode'][i]),source_index=int(human['source_index'][i]),other_episode=int(human['episode'][ih[i]]),other_source_index=int(human['source_index'][ih[i]]),feature_rms=float(dh[i]),action_difference=float(da[i])))
    save(R/'conflicts.json',dict(nearest_pair_thresholds=conflicts,examples=examples,interpretation='Screening only; nearest frozen features are not identical raw observations. No conflicting actions were averaged.'))
    save(R/'manifest.json',manifest);save(R/'excluded.json',rejected);save(R/'quality.json',quality);save(R/'source-hashes.json',source_hashes)
    report=dict(saved_human_takes=len(source_hashes)//2,accepted_human_takes=sum(m['source']=='human' for m in manifest),excluded_takes=len(rejected),human_original_rows=sum(m.get('original_rows',0) for m in manifest),human_rows=len(f),leading_idle_removed=sum(m.get('trimmed_leading',0) for m in manifest),trailing_idle_removed=sum(m.get('trimmed_trailing',0) for m in manifest),groups={k:len(a['spawn']) for k,a in arrays.items()},balanced_repair_rows=len(w),human_cases=17,protected_recovery_cases=31,teacher_repair_cases=17,normal_protection_episodes=64,human_unrepresentable=int((~f).sum()),human_unrepresentable_full_gate=int((~full).sum()),human_zero_gate=int((human['gate']<=1e-7).sum()),conflicts=conflicts,coverage_improved=sum(c['combined_nearest']<c['before'] for c in coverage),coverage_new_within_002=sum(c['combined_nearest']<=.02 for c in coverage),training_updates=0,unity_runs=0,validation_used_for_fit=False,final20_read=False,synthetic_samples_used=False,partial_goal_as_global_terminal=False,old_training_data_unchanged=True,model_unchanged=True,training_ready=False,per_start=[dict(spawn=s,takes=sum(m['source']=='human' and m['spawn']==s for m in manifest),human_rows=int((human['spawn']==s).sum()),sampling_probability=float(w[combined['spawn']==s].sum())) for s in range(1,9)])
    assert all(sha(k)==v for k,v in protected.items());assert all(sha(k)==v for k,v in source_hashes.items())
    save(R/'summary.json',report);save(R/'package-hashes.json',{str(p):sha(p) for p in R.glob('*.npz')})
    print(json.dumps(report,indent=2))

def finish():
    s=read(R/'summary.json');a=np.load(R/'repair-balanced.npz');h=np.load(R/'repair-human.npz');m=read(R/'manifest.json')
    assert len(a['weight'])==3815 and np.isclose(a['weight'].sum(),1)
    assert np.all(a['weight']>0) and np.all(a['imitation_only'])
    assert a['rays'].shape==(3815,250) and a['vec'].shape==(3815,242) and a['action'].shape==(3815,2)
    assert all(np.isfinite(a[k]).all() for k in a.files)
    assert all(np.isclose(a['weight'][a['spawn']==i].sum(),.125) for i in range(1,9))
    assert np.isclose(a['weight'][a['source_kind']==0].sum(),.5)
    assert all('validation' not in x['path'] and 'smoke-tests' not in x['path'] for x in m)
    assert all(sha(k)==v for k,v in read(R/'source-hashes.json').items())
    assert all(sha(k)==v for k,v in read(R/'package-hashes.json').items())
    z=torch.tanh(torch.tensor(h['features']));d,ix=nearest(z,z,h['episode'],h['episode']);difference=np.linalg.norm(h['action']-h['action'][ix],axis=1);hit=(d<=.01)&(difference>.25)
    opposing=int((hit&((h['action']*h['action'][ix]).sum(1)<0)).sum());pause=int((hit&((np.linalg.norm(h['action'],axis=1)<.01)|(np.linalg.norm(h['action'][ix],axis=1)<.01))).sum())
    stats=dict(near_action_disagreements=int(hit.sum()),opposing_direction_pairs=opposing,one_side_paused=pause,required_axis_change_quantiles=np.quantile(np.max(abs(h['base']-h['action']),axis=1),[.5,.9,.95,1]).tolist())
    save(R/'verification.json',dict(package_checks_passed=True,original_recordings_unchanged=True,validation_excluded=True,no_training=True,action_disagreement_details=stats))
    lines=['사용자 복구 시연 데이터 구성 결과',
    '모델 학습0, Unity 실행0, 기존 모델/미로/원본 녹화/기존 학습 데이터 변경0. 새 데이터 패키지만 별도 생성.',
    '', '수집·정제',
    '저장60회 중 성공56회 채택, 재시도4회 제외. 17개 상황 모두 포함. 센서250+242, 기록 순서, 시간 증가, 원래 골 상대관측, 실제행동 일치, 시작 위치와 종료지점 근접, 헤더/종료요약 일치를 확인.',
    '원본1,127행 중 최초 키입력 전 대기83행만 제외해1,044행. 움직임 사이의 정지는 유지. 실패/합성검사 기록과 기존 검증 자료는 포함하지 않음.',
    '', '패키지',
    'repair-human.npz: 사용자 복구1,044행.',
    'repair-teacher17.npz: 기존 모델이 실패한17개 사례의 성공 교사2,771행.',
    'repair-balanced.npz: 위 두 자료3,815행. 시작점 각12.5%, 각시작점 내 상황 균등, 사용자/교사 각각50%, 각상황 내 녹화횟수와 길이 편향 보정. 추출용 가중치이며 아직 학습 미실행.',
    'protect-normal.npz: 정상 성공64회,15,724행.',
    'protect-recovery31.npz: 기존 모델도 성공한31개 복구,8,699행. 빠른 대체교사가 아니라 기존 성공 모델의 실제행동 사용.',
    '보호 자료는 기존 정책 유지용이며 변경 대상 복구 자료와 분리. 이를 한꺼번에 보정망 재학습용으로 섞지 않는다.',
    '', '임시 목표 해석',
    '사용자 시연은 RecoveryCheckpoint에 도달한 짧은 복구 구간이다. 전체 Maze Goal 성공/골보상/가치함수 종결로 취급하지 않는다. 패키지는 행동 모방 전용이며 보상·done을 만들지 않는다. 이어지는 원래 골 주행은 기존 교사 자료와 별도 실제 주행 검증으로 확인해야 한다.',
    '사용자 시작은 실패 위치에 새로 배치하고 속도0/새 센서이력을 사용한 것이다. 과거 실패의 운동 이력까지 일치하는 재현 자료는 아니다.',
    '', '학습 전 발견 사항',
    f'현재 보정범위/상한으로 사용자734/1,044행({734/1044:.1%})의 명령을 정확히 표현할 수 없다. 보정을 최대로 켜도460행({460/1044:.1%})은 축별0.3 상한 밖이다. 비활성111행도 있다. 이 수치는 동일 시연 명령의 표현 가능성이며 다른 탈출 행동의 불가능성을 뜻하지 않는다.',
    f'사용자 다른 시연의 최근접 특징RMS<=0.01, 행동차이>0.25인97행이 발견됐다. 정반대 방향(내적<0)은{opposing}행, 한쪽 정지는{pause}행. 주로 직진/대각선/멈춤 전환 차이다. 원본 행동을 평균내거나 임의로 교체하지 않았고 conflicts.json에 검토 대상을 남겼다.',
    '사용자 vs 정상/기존성공 보호 자료의 최근접 비교에서는 동일 기준의 큰 차이가0행. 모든 미래 상태에서 충돌이 없다는 증명은 아니다.',
    '기존 실패 대표17개 중10개는 새 자료를 더했을 때 가장 가까운 학습 관측까지의 거리가 감소했다. 그중 근접기준0.02 안은4개다. 나머지는 과거 이력과 녹화 시작 이력이 다를 수 있어 동일 실패상태 복구 성공을 아직 주장할 수 없다.',
    '', '다음 단계',
    '1. 당장은 추가 녹화보다 현재 성공 정책 전체 동결 + 복구망의 방향/속도 표현 범위 및 활성화 제한을 수정한다. 단순 상한 확대가 아니라 정상/기존복구31개 보호가 함께 필요하다.',
    '2. 비슷한 관측에서 직진/대각선/정지 목표가 갈리는 구간은 성공 궤적의 일관성을 기준으로 선택하거나 정지 의도를 분리한다. 상충 행동의 단순 평균을 목표로 만들지 않는다.',
    '3. 학습 전에 정상/보호 관측의 행동 보존과 복구 시연의 표현 가능성을 검사한다. 새 패키지를 이전 제한 보정망에 그대로 넣지 않는다.',
    '4. 승인된 다음 학습은 우선2만 표본1회에서 기존 정상64회/복구16개로 확인한다. 기존 목표·센서·잡음0·시간제한을 유지하고6번 시간/추락/개별 기존 성공을 보호한다. 통과 시 요청된 회차별 기록을 이어간다. 시연 표본과 환경 스텝은 구분한다.',
    '현재 판정: 데이터 구성 및 형식 검증 완료. 현재 구조 그대로 학습 재개는 보류. 추가 사용자 입력은 필요 없으며 구조 점검부터 진행 가능.',
    '', '시작점 | 사용자 성공회수 | 정제행 | 복구 데이터 추출비중']
    lines += [f'{x["spawn"]} | {x["takes"]} | {x["human_rows"]} | {x["sampling_probability"]:.1%}' for x in s['per_start']]
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8')
    print('Package verified and report saved; no training.')

if __name__=='__main__':finish() if len(sys.argv)>1 and sys.argv[1]=='finish' else main()
