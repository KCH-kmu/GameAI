import json
from pathlib import Path
import torch
from MazeScopedReplayData import read,save,sha,C
R=Path('Diagnostics/FourStagePPO');reports=[read(R/f'evaluation-{i}.json') for i in range(4)]
training=[read(R/f'round{i}/completed.json') for i in range(1,4)];assert sum(t['additional_steps'] for t in training)==60000
init=torch.load(R/'initial-policy.pt',weights_only=False);root=Path('results/MazeFourStagePPO_02/MazePurePolicy')
for i in range(1,4):
    ck=torch.load(root/f'MazePurePolicy-{i*20000}.pt',weights_only=False);assert int(ck['global_step']['_GlobalSteps__global_step'])==i*20000
    diffs=[k for k,v in init.items() if not torch.equal(v,ck['Policy'][k])];assert diffs and all(k.startswith('action_model.') and 'log_sigma' not in k for k in diffs)
bm={d['slot']:d for d in (read(p) for p in (C/'fourstage/r0').glob('*.json'))}
for i in range(1,4):
    for p in (C/f'fourstage/r{i}').glob('*.json'):
        d=read(p);b=bm[d['slot']];assert d['seed']==b['seed'];assert d['rows'][0]['observations']==b['rows'][0]['observations']
assert sha('Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx')==read(R/'protocol.json')['original_hash']
save(R/'summary.json',dict(protocol=read(R/'protocol.json'),training=training,reports=reports,extension=read(R/'extension.json'),model_deployed=False,encoder_and_sigma_unchanged=True,physical_initial_conditions_unchanged=True))
lines=['4단계 진입 보상 PPO 실험 결과','구역: 노랑[-19,-20..19,20],초록[-11,-9.5..11,9.5],파랑[-7,-5.5..7,5.5],갈색[-4.5,-2..4.5,2]. 실제 벽 기준, 골은(0,0).','단계별 최초 순차진입+0.1(총0.4),골+5(기존씬설정 유지). 정상통과/왕복/순간이동/안쪽초기화 검증 완료. 미로/장애물/골 위치 변경 없음. 현재 장애물 비활성 개발조건 유지.','기존 성공정책 초기화, 기존관측인코더/행동표준편차 고정, 방향과속도를 정하는17752개 행동파라미터 PPO학습. critic은 새 보상에 맞춰 초기화. 원정책/시연 복구보정 on-off 제어기 없음. 기존학습된 공간게이트 구조는 유지하므로 새 단순신경망 실험은 아니다.','시연 표본 재표집0, 환경 전환정확히60000=20000x3. PPO optimizer호출666회, 전부행동가중치변경. 원모델보존. 새데모BC없음; 시연으로학습된 기존정책을초기값으로 활용.','학습은기존표준편차0.33605/0.33487의PPO샘플링; 평가추가잡음0. 학습/평가행동조건차이 있음. 성공여부와총보상추세는같은지표가아님.','평가 도착시간은 성공회차만의 평균이므로 성공률이 떨어진 후보를 시간만으로 개선 판정하지 않는다.','누적환경스텝 | 성공/64 | 추락 | 성공평균초 | 성공보정시간 | 보호통과']
for i,d in enumerate(reports):lines.append(f"{i*20000} | {d['goals']} | {d['falls']} | {d['seconds']} | {d['normalized_arrival']} | {d['protection_passed']}")
for i,d in enumerate(reports):
    lines+=['',str(i*20000)+'스텝 시작점 | 성공/8 | 추락 | 노랑/초록/파랑/갈색진입 | 성공평균초 | 성공보정시간']
    for r in d['per_start']:
        a=r['after'];lines.append(f"{r['spawn']} | {a['goals']} | {a['falls']} | {r['stages']} | {a['seconds']} | {a['normalized_arrival']}")
lines+=['','추가2회 허용: '+str(read(R/'extension.json')['approved']),'기존정상성공률/6번시간을포함한각시작점시간보호및보정시간1%개선이동시에필요. 미충족후보는적용하지않음.','이실험은4단계보상을기존복합정책에PPO로연결한결과다. 단계보상그자체의효용을단정하려면동일초기값의보상OFF대조군이추가로필요하다. 실패원인을보상설계하나로단정하지않는다.','검증16/최종holdout20을학습에사용하지않음. 별도기존64회정상주행평가만수행. 기존원본장애물조건의최종제출성능검증은아직별도과제다.']
(R/'result-ko.txt').write_text('\n'.join(lines),encoding='utf8');print('Final audit passed; extension',read(R/'extension.json')['approved'])
