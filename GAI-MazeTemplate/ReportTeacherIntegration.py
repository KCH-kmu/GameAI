import json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from PrepareTeacherCollection import ROOT
def report():
    data=json.loads((ROOT/'data-audit.json').read_text());rec=json.loads((ROOT/'recovery-audit.json').read_text());package=json.loads((ROOT/'integration-package.json').read_text());stats=json.loads((ROOT/'collection-progress-summary.json').read_text())
    confirmation=json.loads((ROOT/'confirmation-audit.json').read_text()) if (ROOT/'confirmation-audit.json').exists() else dict(passed=0,n=8,results=[])
    counts=defaultdict(lambda:[0,0,0])
    for r in stats:
        c=counts[r['split'],r['spawn'],r['mode']];c[0]+=r['goals'];c[1]+=r['n'];c[2]+=r['falls']
    train=[d for d in rec['decisions'] if d['split']=='train'];dev=[d for d in rec['decisions'] if d['split']=='development'];critical={}
    for s in [1,4]:
        t=[d for d in train if d['spawn']==s];v=[d for d in dev if d['spawn']==s]
        critical[str(s)]=dict(train_eligible=sum(d['train_eligible'] for d in t),train_total=len(t),development_passed=sum(d['chosen'] is not None and d['chosen']['qualified'] for d in v),development_total=len(v))
    gates={'full_sensor_action_validation':not data['issues'] and all(r['full_observations'] and r['same_noise'] for r in rec['results']),'reconstruction_exclusions_enforced':all(d['chosen']['matched'] for d in train if d['train_eligible']),'split_separation':data['train_development_seed_overlap']==0,'normal_training_coverage':all(counts['train',s,m][0]>=10 for s in range(1,9) for m in ['fixed','high','native']),'normal_development_coverage':all(counts['development',s,m][0]>=4 for s in range(1,9) for m in ['fixed','low','high','native']),'priority_train_recovery_coverage':all(c['train_eligible']>=2 for c in critical.values()),'frozen_teacher_recovery_development':rec['development_passed']==rec['development_cases'],'unchanged_models':data['models_unchanged']}
    hashes=json.loads((ROOT/'preservation.json').read_text());gates['unchanged_models']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    gates['fresh_recovery_confirmation']=confirmation['passed']==confirmation['n'] and len(confirmation['results'])==8
    ready=all(gates.values())
    outcome=dict(training_steps=0,ready_for_integration_training=ready,gates=gates,priority_recovery=critical,normal_successes=data['successful_complete_episodes'],normal_episodes=data['episodes'],normal_decisions=data['total_decision_rows'],recovery_cases=rec['cases'],recovery_rollouts=rec['rollouts'],recovery_train_eligible=len(rec['training_manifest']),development_recovery_passed=rec['development_passed'],development_recovery_total=rec['development_cases'],future_training='When separately authorized: 20k x 3, growth review, 20k x 2, aggregate all five checkpoints. No optimizer run in this task.')
    outcome['fresh_confirmation_passed']=confirmation['passed'];outcome['fresh_confirmation_total']=confirmation['n']
    (ROOT/'readiness.json').write_text(json.dumps(outcome,indent=2))
    lines=['교사 시연 수집·통합 준비 검증','학습 스텝 0. 모델 가중치와 배포 모델 변경 없음.','',f'판정: {"보호된 통합 학습 시작을 위한 데이터 검증 통과" if ready else "자료 패키지는 준비됐지만 통합 학습 보호 기준 미통과"}',f'기준별 결과: {gates}',
    '',f'정상 주행 {data["episodes"]}회 중 성공 {data["successful_complete_episodes"]}회, 전체 {data["total_decision_rows"]:,}개 결정 기록.',
    '매 결정에 레이250+벡터242, 위치/속도, 평균 행동, 가우시안/표준편차, 실제 행동/적용 이동, 접촉, 단계/단계 보상 기록.',
    '학습 후보와 개발 검증을 수집 전에 시드 가족별로 분리. 기존 최종 검증 20개 상태는 로드/학습/선별에 사용하지 않음.',
    '통과율은 교사들의 신규 시드 수집 결과이며 학습에 의한 성능 향상 수치가 아니다.',
    '', '시작점 | 학습 후보 고정/기존잡음/큰잡음 (성공/시도,추락) | 개발 검증 고정/저잡음/기존잡음/큰잡음']
    for s in range(1,9):
        def fmt(split,m):
            g,n,f=counts[split,s,m];return f'{g}/{n},F{f}'
        lines.append(f'{s} | '+ ' / '.join(fmt('train',m) for m in ['fixed','high','native'])+' | '+' / '.join(fmt('development',m) for m in ['fixed','low','high','native']))
    lines+=['','교사 충돌의 실제 결과',f'새로 수집한 32상태 × 6교사 = {rec["rollouts"]}회 재현. 원본과 같은 환경 슬롯·행동 prefix로 전체 센서 이력을 재구성하고, 분기 후 같은 Gaussian을 적용했다.',
    '6교사: Orbit, 이전Late, Local, 마지막복구Late, Rest, H40. 경로 교사/정답 방향 강제 없이 각 모델이 행동했다.',
    '복구 통과: 10초 안에 골 도달, 또는 10초 안에 반경1.5m를 벗어나 2초 이상 유지하고 이후 원래 영역에서 2초 이상 다시 멈추지 않으면서 골 도달. 추락·시간초과하면 제외.',
    '초기 판정의 단순 재진입0/반경밖 2초 조건은 2.6초 만의 골 도달과 탈출 전 일시적 경계 왕복을 잘못 탈락시켰다. 실제 골/재정체 기준으로 전체 후보에 동일하게 재계산했다. 개발 검증은 이 판정 수정에 사용됐으므로 독립 최종 시험 성적이 아니다.',
    f'위치·속도·센서/잡음 재현 오류로 제외한 회차: {len(rec["issues"])}.',
    f'학습용 24상태에서 선택된 성공 복구: {len(rec["training_manifest"])}개. 개발 8상태에는 학습용 결과로 미리 고른 교사를 적용해 {rec["development_passed"]}/8 통과.',
    '개발 상태에서 가장 잘하는 교사를 사후 선택해 점수를 높이지 않았다. 개발 실패를 학습으로 옮기지 않는다.',
    '', '상태 | 분리 | 선정 교사 | 탈출초 | 이후 결과 | 통과']
    for d in rec['decisions']:
        c=d['chosen'];lines.append(f'{d["case_id"]} | {d["split"]} | '+(f'{c["label"]} | {c["escape_seconds"]:.2f} | {c["outcome"]} | {c["qualified"]}' if c else '선정 불가'))
    lines+=['',f'판정 수정 후 별도 확인: 교사/기준을 고정하고 아직 복구 비교에 사용하지 않은 8개 원본 에피소드에서 새 상태를 선택, {confirmation["passed"]}/8 통과. 이 8개도 학습 패키지에 제외. 과거 최종20상태는 계속 미사용.']
    for c in confirmation['results']:lines.append(f'확인 S{c["spawn"]} {c["label"]}: {c["outcome"]}, 분기 후 {c["seconds_after_branch"]:.2f}초, 탈출 {c["escape_seconds"]:.2f}초, 재정체 {c["restall"]}, 통과 {c["qualified"]}')
    if (ROOT/'remaining-gaps.json').exists():
        gaps=json.loads((ROOT/'remaining-gaps.json').read_text())
        lines+=['','남은 보강 대상 (확인 상태는 학습에 편입하지 않음)']
        for g in gaps:lines.append(f'S{g["spawn"]}: {g["outcome"]}, 최종 위치 {g["final_position"]}, 단계 {g["final_stage"]}, 탈출 {g["escape_seconds"]:.2f}초, 마지막 구간 접촉 {g["last10sec_contacts"]}. 같은 유형의 새 학습용 시드/원본에서 탈출뿐 아니라 다음 코너와 골까지 이어지는 시연을 확보해야 한다.')
    lines+=['','통합 자료 처리',f'integration-train.npz: {package["rows"]:,}행 (정상 {package["normal_rows"]:,}, 복구 {package["recovery_rows"]:,}).',
    f'복구 교사가 선택된 원본 성공 궤적은 해당 분기 이후 목표를 제거해 상충하는 지시가 함께 들어가지 않도록 했다. 제거 대상 원본: {len(package["removed_source_suffixes"])}개.',
    f'중복 행 제거 {package["duplicate_rows_removed"]}, 동일 전체 관측에서 반대 행동인 그룹 격리 {package["opposing_identical_observation_groups_quarantined"]}.',
    '시작점별 총 샘플링 확률12.5%, 정상 성공 최소75%, 복구 최대25%. 독립 복구가 3개 미만인 시작점은 복구 비중을 더 낮춘다. 각 종류 안에서는 에피소드별 동일 비중. 길게 멈춘 자료나 단 하나의 짧은 복구가 학습을 지배하지 않도록 가중치를 저장했다.',
    '학습 타깃은 검증된 성공 주행의 실제 행동. 평균 행동과 잡음도 보존한다. 큰 잡음 성공 행동 전체를 단순 평균내는 학습은 허용하지 않으며 실제 주행 보호 검증이 필요하다.',
    '개발 검증: development-success-candidates.npz와 개발 recovery case들. 최종 검증 집합과 별개.',
    '', '다음 단계',
    '미통과 항목이 있으면 그 실패 구간과 같은 유형의 새로운 학습용 상태에서 교사/사람 복구 시연을 더 확보한다. 개발 실패 상태 자체를 학습 자료로 편입하지 않는다.',
    '데이터 통과는 단일 학생 모델의 성공률 보장이 아니다. 통합 후 별도 승인된 학습과 같은 조건의 전체 시작점 평가가 필요하다.',
    '향후 학습: 20,000스텝 x 3회 저장·평가 → 성장 검토 → 추가 2회 저장·평가 → 5회 종합. TRAINING_WORKFLOW.txt에 지속 지침 기록.',
    '이번에는 어떤 학습도 실행하지 않았다.']
    (ROOT/'report-ko.txt').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(outcome,ensure_ascii=False))
if __name__=='__main__':report()
