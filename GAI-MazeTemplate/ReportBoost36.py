import json
from pathlib import Path
from BoostTeacher36 import B,ROOT
def report():
    d=json.loads((B/'readiness.json').read_text());t=json.loads((B/'train-audit.json').read_text());cases=json.loads((B/'cases.json').read_text());frozen=json.loads((B/'frozen-teachers.json').read_text())
    lines=['3·6번 복구 시연 보강 및 통합 준비 재검증','학습 스텝: 0. 기존 모델/장면의 실행 정책 교체 없음.',
      '판정: '+('보호된 통합 학습을 시작하기 위한 자료 검증 통과' if d['ready'] else '통합 학습 준비 미통과 — 아래 검증 실패 유지'),'',
      '최초 새 시드64개는 사전에 슬롯0~31을 학습용,32~63을 개발 검증용으로 분리했다. 6번 희귀 배회 구간을 위해 추가192회를 수집했으며, 추가 회차0~3은 학습용128회,4~5는 개발용64회로 실행 전에 분리했다.',
      '기존 검증 실패의 좌표/증상은 문제 구간 정의에만 참조했다. 검증 상태의 prefix·센서·행동을 학습 자료로 옮기지 않았다.',
      '3번은 내부 벽 하단의 후속 코너, 6번은 이전 배회 위치 반경2m에서 상태를 추출했다. 6번은 이전과 같은 출발교사 OldLate로 새 관측/행동 이력을 만들었다. 초기 Orbit 단독 예비실험은 해당 상태를 충분히 포함하지 않아 통합 보강 자료로 채택하지 않았다.',
      f'추출 학습 상태 {sum(c["split"]=="train" for c in cases)}개, 새 개발 상태 {sum(c["split"]=="development" for c in cases)}개. 각 학습 상태에 Orbit/이전Late/Local/복구Late/Rest/H40을 같은 행동prefix·환경슬롯·Gaussian으로 적용했다.',
      '통과 기준은 직전 작업 이후 고정: 10초 내 골 또는 10초 내 반경1.5m 탈출+2초 유지, 이후 2초 이상 재정체 없음, 원래120초 한도 내 골. 추락·시간초과·재현오차 초과 제외.',
      f'새 학습용 자료에서만 교사를 선정한 뒤, 새 검증{sum(c["split"]=="development" for c in cases)}상태와 이전 확인8상태에 적용했다. 검증 실패 후 교사를 사후 교체하지 않았다. 6번 새 검증은 해당 지역에 도달한 독립 원본이2개뿐이라 표본이 작다.',
      '', '새 학습용 교사 비교 (통과/8, 추락, 통과 회차의 분기 후 도착초)']
    for s in ['3','6']:
        lines.append(f'S{s}, 고정한 검증용 교사={frozen[s]}')
        for r in t['ranking'][s]:lines.append(f'  {r["label"]}: {r["qualified"]}/{r["n"]}, 추락{r["falls"]}, {r["seconds"]:.2f}초')
    lines+=['',f'선정된 새 학습용 복구: {d["new_train_recoveries"]}. 실제 적용 행동과 전체 레이250+벡터242, 평균 행동, 잡음, 접촉, 단계 기록 포함.',
      f'기존 {d["old_rows_preserved"]:,}행을 모두 보존하고 {d["added_rows"]:,}행 추가. 원본 integration-train.npz는 유지, {B.name}/integration-train-v2.npz에 별도 저장.',
      f'새 중복행 제거 {d["new_duplicates_removed"]}, 기존 정답과 동일 전체 입력에서 반대인 새 행 격리 {d["new_opposing_rows_quarantined"]}. 이 검사는 모든 근접 상태의 안전성을 보장하지 않는다.',
      '시작점 확률 각12.5%, 정상 성공 최소75%, 복구 최대25%; 복구가 적은 시작점은 비중 축소. 1·4번 기존 행과 샘플링 가중치는 그대로.',
      f'기존 모델·자료 해시 보존: {d["original_models_and_data_unchanged"]}. 검증 자료 학습 포함: {d["validation_in_training"]}.',
      '',f'검증 {d["validation_passed"]}/{d["validation_total"]} 통과', '집합 | 시작점 | 교사 | 결과 | 탈출초 | 분기후 도착/종료초 | 재현일치 | 통과']
    for r in d['validation']:lines.append(f'{r["split"]} | {r["spawn"]} | {r["label"]} | {r["outcome"]} | {r["escape_seconds"]:.2f} | {r["seconds_after_branch"]:.2f} | {r["matched"]} | {r["qualified"]}')
    old=json.loads((ROOT/'confirmation-audit.json').read_text())['results']
    lines+=['','이전 동일 확인 상태의 변화']
    for s in range(1,9):
        a=next(r for r in old if r['spawn']==s);b=next(r for r in d['validation'] if r['spawn']==s and r['split']=='prior_confirmation')
        lines.append(f'S{s}: {a["label"]} {a["outcome"]}, 탈출{a["escape_seconds"]:.2f}초 -> {b["label"]} {b["outcome"]}, 탈출{b["escape_seconds"]:.2f}초; 통과 {a["qualified"]}->{b["qualified"]}')
    lines+=['','변경하지 않은 시작점의 동일 상태 도착시간 보호 (기존 대비5%+0.25초 이내)']
    for c in d['unchanged_start_controls']:lines.append(f'S{c["spawn"]}: {c["old_seconds"]:.2f} -> {c["new_seconds"]:.2f}초, 유지={c["preserved"]}')
    lines+=['','해석 및 다음 단계',
      '이 결과는 교사/자료의 준비 검증이다. 학생 모델을 학습하거나 학생 성공률이 개선됐다고 주장하는 결과가 아니다.',
      '6번 이전 확인 상태에서 탈출은24.6초→1.1초로 빨라졌지만 분기부터 골까지는47.24초→52.38초로 약5.14초 느려졌다. 복구 준비 기준은 통과했으나 도착 시간 최적화까지 완료된 것은 아니다. 3번 새 개발 사례 중에는 골까지69.95초 걸린 사례도 있다.',
      '1·4번 및 기존 성공 행동은 가중치/기존 시연 보존과 동일 확인 상태 주행으로 점검했다. 통합 학습 후의 성능 보존은 아직 검증되지 않았다.',
      '검증 미통과 사례는 성공으로 간주하거나 학습으로 편입하지 않는다. 같은 유형의 별도 학습용 상태에서 추가 복구 자료/교사 능력이 필요하다.',
      '기존 최종20개 검증 상태는 계속 미사용. 기존 확인8상태는 재검증에만 사용했다.',
      '향후 학습이 별도로 승인되면 20,000스텝 ×3회 체크포인트/성공률/추락/보정시간 기록, 성장 검토 후 추가2회, 전체5회 종합. 이번 학습0.']
    (B/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8');print('Report saved',B/'report-ko.txt')
if __name__=='__main__':report()
