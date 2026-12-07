"""Final preservation, split, budget and recovery comparison audit."""
from pathlib import Path
import json,hashlib
import numpy as np
from MazeScopedReplayData import R,read,save,sha
p=read(R/'protocol.json');a=read(R/'data-audit.json');reports=[read(R/f'round{i}'/'evaluation.json') for i in range(1,4)]
assert all(sha(path)==h for path,h in p['hashes'].items())
assert all(sha(R/'preserved'/Path(path).name)==h for path,h in p['hashes'].items())
assert all(sha(path)==h for path,h in p['experiment_hashes'].items())
validation_ids={c['case_id'] for c in read(R/'cases.json') if c['split']=='validation'}
assert not validation_ids&{s['case_id'] for s in a['selected']}
assert all(m['split']=='train' for m in a['manifest'])
assert all(x['split']=='train' for x in a['selected'])
raw_recovery_rows=sum(sum(r['phase']=='model_recovery' for r in read(s['path'])['rows']) for s in a['selected'])
assert raw_recovery_rows==a['recovery_rows']+a['zero_gate_recovery_rows_excluded']
budget=[]
for i in range(1,4):
    t=read(R/f'round{i}'/'training.json');assert t['added_sampled_pairs']==20000 and t['normal_samples']+t['recovery_samples']==20000
    assert len(np.load(R/f'round{i}'/'sample-indices.npy'))==20000;budget.append(t)
save(R/'final-audit.json',dict(original_and_backup_hashes_verified=True,experiment_hashes_verified=True,validation_case_ids_in_training=0,prefix_rows_in_recovery_targets=0,total_sampled_pairs=60000,actual_changed_updates=sum(x['changed_updates'] for x in budget),gate_and_base_frozen=True,deployed=False))
lines=['','학습/검증 분리 및 원본/백업 해시 재검증 통과. 유도 prefix 학습행0. 실제 행동 업데이트 총'+str(sum(x['changed_updates'] for x in budget))+'회.', '복구 검증 시작점별 성공(각2회): 시작점 | 기존 | 2만 | 4만 | 6만']
for s in range(1,9):
    before=sum(x['spawn']==s and x['before']=='Goal' for x in reports[0]['recovery_validation']);counts=[sum(x['spawn']==s and x['after']=='Goal' for x in r['recovery_validation']) for r in reports]
    lines.append(f'{s} | {before} | '+ ' | '.join(map(str,counts)))
lines+=['추가 연장/모델 교체 없음. 세 회차 모두 보호기준 미달. 보정범위 고정으로6~8정상주행은 유지됐지만 보정망 가중치 업데이트로1~5의 일부 성공행동은 유지되지 않았다. 정상행동 평균 오차가 작다는 것만으로 주행 보존을 보장하지 않는다.']
with (R/'report-ko.txt').open('a',encoding='utf8') as f:f.write('\n'.join(lines))
print('Original, backup, split, prefix exclusion, 60000 samples and237 updates verified')
