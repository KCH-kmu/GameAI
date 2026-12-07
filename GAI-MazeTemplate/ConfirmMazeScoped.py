"""Unchanged candidate repeat check; no parameter selection or updates."""
import json,statistics
from MazeScopedCorrection import R,C,read,save,sha
from AnalyzeIntegratedGrowth import metrics
files=list((C/'scoped/confirm-dense').glob('*.json'));assert len(files)==64
ds=[read(p) for p in files];prior={read(p)['slot']:read(p) for p in (C/'scoped/eval-dense').glob('*.json')};rows=[]
reference=read(R/'dense-evaluation.json')['per_start']
for d in ds:
    assert d['seed']==119100003+d['slot']*100003 and d['rows'][0]['observations']==prior[d['slot']]['rows'][0]['observations']
    assert all(max(abs(v) for v in x['sigma'])==0 for x in d['rows'])
for s in range(1,9):
    sub=[d for d in ds if d['spawn']==s];a=reference[s-1]['reference'];b=metrics(sub);ratio=b['seconds']/a['seconds'] if b['seconds'] and a['seconds'] else None
    ok=b['goals']==8 and b['falls']==0 and (s>=7 or ratio is not None and ratio<=1.01)
    rows.append(dict(spawn=s,reference=a,confirmation=b,time_ratio=ratio,passed=ok))
integrity=read(R/'candidate-integrity.json');assert all(sha(p)==h for p,h in integrity['hashes'].items())
protocol=read(R/'protocol.json');assert all(sha(p)==h for p,h in protocol['hashes'].items())
result=dict(totals=metrics(ds),per_start=rows,passed=all(x['passed'] for x in rows),model_unchanged=True,optimizer_steps=0,limitations='Different seeds but zero noise: repeated fixed-condition rollout, not64 independent new routes or a stochastic robustness claim.')
save(R/'confirmation.json',result);summary=read(R/'summary.json');summary['confirmation']=result;summary['final_candidate']='dense' if result['passed'] else None;summary['training_resumed']=False;summary['deployed']=False;save(R/'summary.json',summary)
lines=['','후보 변경 없는 확인 주행: '+str(result['totals']), '통과='+str(result['passed']), '시작점 | 성공/8 | 추락 | 기준초->확인초 | 시간비']
for x in rows:
    a,b=x['reference'],x['confirmation'];lines.append(f'{x["spawn"]} | {b["goals"]} | {b["falls"]} | {a["seconds"]}->{b["seconds"]} | {x["time_ratio"]}')
lines+=['추가 가중치학습0. 수정 손실/원본 모델 해시 유지. 기존 정책 모든 텐서 일치, 추가된 것은 센서특징 gate 버퍼3개. ONNX 입력 obs_0/obs_1만 사용.', '잡음0 고정조건 확인이며 다른 골 위치/센서잡음/미관측 상태에서의 보존을 보장하지 않는다. 검증한 주행 성능 보존이며 모든 상태에서 행동이 정확히 동일하다는 뜻은 아니다.', '기존 배포 모델 미교체, 후보만 별도 저장. 추가 학습 미실행.']
with (R/'report-ko.txt').open('a',encoding='utf8') as f:f.write('\n'.join(lines))
print(json.dumps(dict(totals=result['totals'],passed=result['passed'],per_start=[dict(spawn=x['spawn'],seconds=x['confirmation']['seconds'],ratio=x['time_ratio']) for x in rows]),indent=2))
