"""Verify continuation budget, identical initialization conditions, model integrity and growth."""
import json
from pathlib import Path
import torch
from MazeScopedReplayData import read,save,sha,C
R=Path('Diagnostics/FourStagePPO');root=Path('results/MazeFourStagePPO_02/MazePurePolicy')
assert read(R/'batch/progress.json')['phase']=='complete'
audit=read(root/'step-audit.json');assert audit['accepted_transitions']==300000
reports=[read(R/f'evaluation-{i}.json') for i in range(16)]
training=[read(R/f'round{i}/completed.json') for i in range(1,16)]
assert sum(t['additional_steps'] for t in training[3:])==240000
initial=torch.load(R/'initial-policy.pt',weights_only=False)
baseline={d['slot']:d for d in (read(p) for p in (C/'fourstage/r0').glob('*.json'))}
integrity=[]
for i in range(4,16):
    ck=torch.load(root/f'MazePurePolicy-{i*20000}.pt',weights_only=False);assert int(ck['global_step']['_GlobalSteps__global_step'])==i*20000
    changed=[k for k,v in initial.items() if not torch.equal(v,ck['Policy'][k])]
    assert changed and all(k.startswith('action_model.') and 'log_sigma' not in k for k in changed)
    ds=[read(p) for p in (C/f'fourstage/r{i}').glob('*.json')];assert len(ds)==64
    for d in ds:
        b=baseline[d['slot']];assert d['seed']==b['seed'] and d['rows'][0]['observations']==b['rows'][0]['observations']
        assert d['stage_reward']<=.40001 and all(max(map(abs,r['sigma']))==0 for r in d['rows'])
    integrity.append(dict(step=i*20000,checkpoint_verified=True,physical_initial_observations_identical=True,actor_changed=True,encoder_and_sigma_preserved=True))
assert sha('Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx')==read(R/'protocol.json')['original_hash']
best=max(reports[1:],key=lambda r:(r['goals'],-r['falls'],-(r['normalized_arrival'] or 1e9)))
summary=dict(starting_steps=60000,added_steps=240000,total_steps=300000,additional_optimizer_updates=sum(t['optimizer_updates'] for t in training[3:]),total_optimizer_updates=sum(t['optimizer_updates'] for t in training),best_trained_round=best['round'],best_trained_goals=best['goals'],final=reports[-1],reports=reports,integrity=integrity,original_preserved=True,deployed=False,learning_conditions_changed=False,discarded_queued=audit['discarded_queued_transitions'])
save(R/'summary-300k.json',summary)
lines=['4단계 PPO 누적30만 환경스텝 결과','6만 체크포인트에서24만 추가,2만씩12회 계속학습. 요청에따라 중간성능저하에도30만까지완료. 기존모델보존, 후보적용안함.','환경/보상/학습률/초기모델/관측인코더고정/행동표준편차고정 조건 유지. 체크포인트 보관 개수만100으로 늘림. 각2만마다 동일8시작점x8회 고정행동 검증. 학습은PPO샘플링,평가는추가잡음0.','시연오차학습이아닌실제환경보상PPO. 골+5,4단계최초순차진입각+0.1,120초제한,기존시작점시간보정유지. 장애물비활성개발조건유지.','총optimizer업데이트 '+str(summary['total_optimizer_updates'])+',이번추가 '+str(summary['additional_optimizer_updates'])+'. 범위밖대기전환 '+str(audit['discarded_queued_transitions'])+'개는학습스텝에포함하지않음.','누적스텝 | 골성공/64 | 추락 | 시간초과 | 노랑/초록/파랑/갈색진입 | 성공평균초 | 성공보정시간 | 보호통과']
for d in reports:
    stage=[sum(r['stages'][j] for r in d['per_start']) for j in range(4)]
    lines.append(f"{d['round']*20000} | {d['goals']} | {d['falls']} | {d['timeouts']} | {stage} | {d['seconds']} | {d['normalized_arrival']} | {d['protection_passed']}")
lines+=['','학습후보중최고: '+str(best['round']*20000)+'스텝,성공'+str(best['goals'])+'/64. 동률은추락적음/보정시간짧음순. 기준모델은별도로비교.','시간은성공회차만평균이므로성공률다른후보의평균시간만비교하여성장으로판단하지않음.']
for d in reports:
    lines+=['',str(d['round']*20000)+'스텝: 시작점 | 성공/8 | 추락 | 단계진입 | 성공도착초 | 보정시간']
    for r in d['per_start']:
        a=r['after'];lines.append(f"{r['spawn']} | {a['goals']} | {a['falls']} | {r['stages']} | {a['seconds']} | {a['normalized_arrival']}")
lines+=['','이평가는같은조건의반복개발검증이다. 별도최종holdout20과기존복구validation16은이번학습/평가에사용하지않음. 원본장애물조건의제출성능검증과다름.','30만까지누적량만늘린실험이며,단계보상OFF대조군이나처음부터새모델학습은아니다. 보상설계자체효용과기존복합모델PPO적응을분리하여해석해야한다.']
(R/'result-300k-ko.txt').write_text('\n'.join(lines),encoding='utf8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['reports','integrity','final']},indent=2));print('FINAL',reports[-1]['goals'],reports[-1]['falls'],reports[-1]['seconds'])
