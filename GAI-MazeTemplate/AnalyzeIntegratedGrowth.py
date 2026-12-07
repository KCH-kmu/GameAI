"""Matched full-start evaluation, exact-budget audit, and extension decision."""
import json,statistics,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('Diagnostics/IntegratedGrowth');EVAL=Path('Diagnostics/TeacherCollection/integrated-evaluation');MODES=['fixed','low','high','native']
REF={r['spawn']:r['reference_seconds'] for r in json.loads(Path('Diagnostics/start-time-references.json').read_text())['rows']}
def read_round(i):
    ds=[]
    for m in MODES:
        files=list((EVAL/f'r{i}-{m}').glob('*.json'));assert len(files)==64,(i,m,len(files))
        ds += [json.loads(p.read_text()) for p in files]
    return ds
def metrics(ds):
    gs=[d for d in ds if d['outcome']=='Goal']
    return dict(n=len(ds),goals=len(gs),falls=sum(d['outcome']=='Fall' for d in ds),timeouts=sum(d['outcome']=='Timeout' for d in ds),stage1=sum(d['highest_stage']>=1 for d in ds),stage2=sum(d['highest_stage']>=2 for d in ds),seconds=statistics.mean(d['seconds'] for d in gs) if gs else None,normalized_arrival=statistics.mean(d['seconds']/REF[d['spawn']] for d in gs) if gs else None)
def analyze(i):
    current=read_round(i);base=read_round(0);bm={(d['mode'],d['slot']):d for d in base};rows=[];violations=[];six=[]
    for d in current:
        b=bm[d['mode'],d['slot']];assert d['spawn']==b['spawn'] and d['seed']==b['seed'];assert not d['teacher'] and not d['source_case']
        assert d['rows'][0]['observations']==b['rows'][0]['observations']
        for x,y in zip(d['rows'],b['rows']):assert x['gaussian']==y['gaussian'] and x['sigma']==y['sigma']
    for m in MODES:
      for s in range(1,9):
        ds=[d for d in current if d['mode']==m and d['spawn']==s];bs=[d for d in base if d['mode']==m and d['spawn']==s];a,b=metrics(bs),metrics(ds)
        common=[d for d in ds if d['outcome']=='Goal' and bm[m,d['slot']]['outcome']=='Goal']
        before_time=statistics.mean(bm[m,d['slot']]['seconds'] for d in common) if common else None;after_time=statistics.mean(d['seconds'] for d in common) if common else None
        paired_ratio=after_time/before_time if common else None
        if b['goals']<a['goals']:violations.append(f'{m}/S{s}:goals {a["goals"]}->{b["goals"]}')
        if b['falls']>a['falls']:violations.append(f'{m}/S{s}:falls {a["falls"]}->{b["falls"]}')
        new_falls=sum(d['outcome']=='Fall' and bm[m,d['slot']]['outcome']!='Fall' for d in ds)
        if new_falls:violations.append(f'{m}/S{s}:new paired falls {new_falls}')
        row=dict(mode=m,spawn=s,before=a,after=b,common_successes=len(common),paired_time_before=before_time,paired_time_after=after_time,paired_time_ratio=paired_ratio,new_paired_falls=new_falls)
        rows.append(row)
        if s==6:
            speed_ok=paired_ratio is not None and paired_ratio<=1.01
            if a['goals']==b['goals'] and a['seconds'] and b['seconds']>a['seconds']*1.01:speed_ok=False
            six.append(dict(mode=m,before_seconds=a['seconds'],after_seconds=b['seconds'],before_normalized=a['normalized_arrival'],after_normalized=b['normalized_arrival'],common_successes=len(common),paired_time_ratio=paired_ratio,no_slower_with_1percent_tolerance=speed_ok))
    totals={m:metrics([d for d in current if d['mode']==m]) for m in MODES};before={m:metrics([d for d in base if d['mode']==m]) for m in MODES}
    gain=sum(totals[m]['goals']-before[m]['goals'] for m in MODES);preserved=not violations;speed=all(x['no_slower_with_1percent_tolerance'] for x in six)
    ratios=[r['paired_time_ratio'] for r in rows if r['paired_time_ratio'] is not None];time_growth=bool(ratios) and statistics.mean(ratios)<=.95
    report=dict(round=i,additional_steps=0 if i==0 else 20000,cumulative_steps=i*20000,baseline_model='current recovered late single policy, not teacher ensemble',totals=totals,per_start=rows,six=six,paired_seed_observation_noise_verified=True,preservation_gate=preserved,violations=violations,six_speed_gate=speed,goal_gain=gain,meaningful_growth=gain>=4 or time_growth,eligible_for_extension=preserved and speed and (gain>=4 or time_growth),deployed=False)
    if i:
        import torch
        run=Path('results/MazeIntegratedGrowth/MazePurePolicy');ck=torch.load(run/f'MazePurePolicy-{i*20000}.pt',weights_only=False);assert int(ck['global_step']['_GlobalSteps__global_step'])==i*20000
        initial=torch.load(ROOT/'initial-policy.pt',weights_only=False);changed=[k for k in initial if not torch.equal(initial[k],ck['Policy'][k])];assert changed and all('.correction.' in k for k in changed)
        report['frozen_prior_and_sampling_sigma_unchanged']=True;report['changed_parameter_tensors']=changed
        audit=json.loads((run/'step-audit.json').read_text());assert audit['accepted_transitions']==i*20000
        assert torch.load(run/f'recovery-{i*20000}.pt',weights_only=False)['update_buffer'].num_experiences==0
        r=ROOT/f'round{i}';r.mkdir(exist_ok=True)
        ppo=[json.loads(x) for x in (r/'ppo-updates.jsonl').read_text().splitlines()];bc=[json.loads(x) for x in (r/'bc-updates.jsonl').read_text().splitlines()]
        report.update(ppo_updates=len(ppo),ppo_actor_updates=sum(x['actor_changed'] for x in ppo),bc_minibatches=sum(x['minibatches'] for x in bc),bc_actor_updates=sum(x['changed_updates'] for x in bc),discarded_queued_transitions=audit['discarded_queued_transitions'])
        plan=json.loads((ROOT/'plan.json').read_text());phase1=i==1 and (ROOT/'plan-phase1.json').exists();audit_plan=json.loads((ROOT/'plan-phase1.json').read_text()) if phase1 else plan
        for p,h in audit_plan['hashes'].items():
            path=ROOT/'phase1-source'/Path(p).name if phase1 and (ROOT/'phase1-source'/Path(p).name).exists() else Path(p)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h,p
        report['training_inputs_unchanged']=True
        report['actor_reset_before_round2']=bool(plan.get('reset_actor_at_round')==2 and i>=2)
        report['actor_branch_training_steps']=(i-1)*20000 if report['actor_reset_before_round2'] else i*20000
        (r/'step-audit.json').write_text(json.dumps(audit,indent=2));(r/'completed.json').write_text(json.dumps(dict(steps=20000,cumulative=i*20000,training_finished=True,evaluation_finished=True),indent=2))
    else:r=ROOT/'baseline';r.mkdir(exist_ok=True)
    (r/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['per_start','violations']},indent=2));print('violations',violations)
    if i==3:
        gate=dict(extend=report['eligible_for_extension'],reason='Continue only if current round preserves every start/noise success and fall result, S6 arrival, and shows >=4 additional goals or >=5% paired time improvement.',reviewed_rounds=[1,2,3],actual_steps=60000,current_gate=report['preservation_gate'],six_speed_gate=speed,growth=report['meaningful_growth'])
        (ROOT/'extension-gate.json').write_text(json.dumps(gate,indent=2))
    return report
def finalize():
    baseline=json.loads((ROOT/'baseline/comparison.json').read_text());reports=[json.loads(p.read_text()) for p in sorted(ROOT.glob('round*/comparison.json'))]
    lines=['통합 학습 결과','기존 현재 단일 모델과 같은 시작점/seed/잡음으로 비교. 교사조합 성적과 구분.','조건: 각8시작점 x8회 x4조건=모델별256회. 고정0, 저잡음.003, 기존잡음약.129, 큰잡음약.335. 표준편차 고정.',
    '도착시간 보정=실제 초/시작점별 기존 경로길이 기반 기준초. 실패는 평균도착시간에서 제외되므로 성공률과 공동성공 시드의 시간비도 함께 확인.',
    '학습: 현재 모델과 동일 출력으로 시작하는 방향/속도 보정층. 기존 본체 동결, TRAIN 시연 균형샘플링, 정상행동 soft anchor. 시연8미니배치/정책업데이트. 학습16환경, 평가64환경.',
    '학습에만 시작점 보정 시간벌점 -0.005/s*중앙기준/시작점기준. 장애물 비활성 유지, 시간제한120초, 단계보상 유지. 검증/최종20상태는 학습 미사용.',
    '1회차는 실패 후보로 보존. 2회차 전에 행동모델만 기존 초기값으로 복원하고 독립 TRAIN 성공 궤적 보호손실을 추가했다. critic과 총 실행스텝 장부는 이어간다. 따라서 총실행60k일 때 현재 행동분기의 추가학습은40k이며, 폐기한1회차20k도 비용에서 빠뜨리지 않았다.',
    '', '누적스텝 | 고정골/64 | 저잡음골/64 | 기존잡음골/64 | 큰잡음골/64 | 추락(조건별) | 보호/6번시간']
    for r in [baseline]+reports:lines.append(f'{r["cumulative_steps"]} | '+' | '.join(str(r['totals'][m]['goals']) for m in MODES)+' | '+str([r['totals'][m]['falls'] for m in MODES])+f' | {r["preservation_gate"]}/{r["six_speed_gate"]}')
    for r in reports:
        lines+=['',f'총실행{r["cumulative_steps"]}스텝 / 현재 행동분기{r.get("actor_branch_training_steps",r["cumulative_steps"])}스텝: PPO 행동업데이트{r["ppo_actor_updates"]}, BC 행동업데이트{r["bc_actor_updates"]}', '시작점 | 조건 | 골 전후/8 | 추락 전후 | 보정도착 전후 | 공동성공 시간비']
        for row in r['per_start']:
            a,b=row['before'],row['after'];lines.append(f'{row["spawn"]} | {row["mode"]} | {a["goals"]}->{b["goals"]} | {a["falls"]}->{b["falls"]} | {a["normalized_arrival"]}->{b["normalized_arrival"]} | {row["paired_time_ratio"]}')
        lines+=['위반: '+str(r['violations']),'6번 상세: '+json.dumps(r['six'],ensure_ascii=False)]
    gate=json.loads((ROOT/'extension-gate.json').read_text()) if (ROOT/'extension-gate.json').exists() else None
    lines+=['','3회 이후 연장 판단: '+json.dumps(gate,ensure_ascii=False),'기존 배포 모델과 미리보기 장면은 유지. 평가 미달 후보를 기존 모델로 교체하지 않음.']
    (ROOT/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8')
    summary=dict(completed_rounds=len(reports),actual_additional_steps=sum(r['additional_steps'] for r in reports),extension_gate=gate,deployed=False,final=reports[-1] if reports else baseline)
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2));print('Saved',ROOT/'report-ko.txt')
if __name__=='__main__':
    import sys
    if sys.argv[1]=='final':finalize()
    else:analyze(int(sys.argv[1]))
