"""Read-only TRAIN audit: role split, exact action feasibility, and local conflicts.
No optimizer, Unity execution, environmental perturbation, or validation fitting.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from MazeScopedReplayData import read,save,sha
from MazeScopedCorrection import features
from MazeIsolatedRecovery import build
from MazeAppliedMovementLoss import applied_movement
torch.set_num_threads(2)
R=Path('Diagnostics/RecoveryReadiness')

def feasible(base,gate,target):
    """Exact feasibility in closed residual box after axis clip and unit normalization.
    Unit target permits a radial preimage; interior target has a unique clipped preimage.
    Closed bounds are optimistic because tanh reaches its endpoints only in the limit.
    """
    lo=np.clip(base-.3*np.asarray(gate).reshape(-1,1),-1,1);hi=np.clip(base+.3*np.asarray(gate).reshape(-1,1),-1,1)
    norm=np.linalg.norm(target,axis=1);inside=(norm<1-1e-5);ok=((target>=lo-1e-5)&(target<=hi+1e-5)).all(1)
    low=np.ones(len(base));high=1/np.maximum(np.max(abs(target),axis=1),1e-8)
    valid=np.ones(len(base),dtype=bool)
    for k in range(2):
        t=target[:,k];nz=abs(t)>1e-8;valid&=nz|((lo[:,k]<=1e-5)&(hi[:,k]>=-1e-5))
        l=np.divide(lo[:,k],t,out=np.zeros_like(t),where=nz);h=np.divide(hi[:,k],t,out=np.zeros_like(t),where=nz)
        low=np.maximum(low,np.where(nz,np.minimum(l,h),-np.inf));high=np.minimum(high,np.where(nz,np.maximum(l,h),np.inf))
    return np.where(inside,ok,valid&(low<=high+1e-5))

def nearest(x,y,exclude=None,other=None):
    result=[];ids=[]
    for start in range(0,len(x),128):
        xx=x[start:start+128];d=((xx*xx).sum(1,keepdim=True)+(y*y).sum(1)[None]-2*xx@y.T).clamp_min(0)/x.shape[1]
        if exclude is not None:d[torch.tensor(exclude[start:start+128,None]==other[None,:])]=float('inf')
        v,i=d.min(1);result.extend(v.sqrt().tolist());ids.extend(i.tolist())
    return np.array(result),np.array(ids)

def main():
    R.mkdir(exist_ok=False)
    protected=read('Diagnostics/IsolatedRecovery/protocol.json')['hashes'];protected.update({str(p):sha(p) for p in Path('Diagnostics/IsolatedRecovery').glob('r*/checkpoint.pt')});protected['Diagnostics/IsolatedRecovery/train.npz']=sha('Diagnostics/IsolatedRecovery/train.npz')
    audit=read('Diagnostics/ScopedReplay/data-audit.json');cur={s['case_id']:s for s in audit['teacher_stats'] if s['split']=='train' and s['label']=='current'}
    p=build();p.actor.load_state_dict(torch.load('Diagnostics/IsolatedRecovery/initial.pt',weights_only=False)['Policy']);mu=p.actor.action_model._continuous_distribution.mu
    groups={0:[],1:[]};manifests={0:[],1:[]};cases=[];first_conflicts=[]
    for index,selected in enumerate(audit['selected']):
        current=cur[selected['case_id']];role=0 if current['outcome']=='Goal' else 1
        source=current if role==0 else selected;d=read(source['path']);rr=[r for r in d['rows'] if r['phase']=='model_recovery'];assert d['outcome']=='Goal'
        assert d['pose_error']<=.01 and d['velocity_error']<=.01 and d['observation_error']<=.02
        assert all([len(o) for o in r['observations']]==[250,242] for r in rr)
        assert all(max(abs(v) for v in r['sigma'])==0 for r in rr)
        xs=[];bs=[];gs=[]
        for j in range(0,len(rr),256):
            x,b=features(p,[torch.tensor(np.array([r['observations'][k] for r in rr[j:j+256]]),dtype=torch.float32) for k in [0,1]])
            with torch.no_grad():g=mu.gate(x)
            xs.append(x);bs.append(b);gs.append(g)
        x=torch.cat(xs);b=torch.cat(bs).numpy();g=torch.cat(gs).numpy().flatten();action=np.array([r['applied_movement'] for r in rr],dtype=np.float32)
        f=feasible(b,g,action);full=feasible(b,np.ones(len(g)),action);early=np.array([r['t']-d['branch_seconds']<=2 for r in rr]);zero=g<=1e-7
        item=dict(case_id=selected['case_id'],spawn=d['spawn'],role='protect' if role==0 else 'repair',source=source['path'],teacher=source['label'],original_outcome=current['outcome'],rows=len(rr),blocked=int(zero.sum()),inactive_or_weak=int((g<=.01).sum()),unrepresentable=int((~f).sum()),unrepresentable_even_full_gate=int((~full).sum()),first_2sec_rows=int(early.sum()),first_2sec_blocked=int((zero&early).sum()),first_2sec_unrepresentable=int((~f&early).sum()),branch_gate=float(g[0]),branch_feasible=bool(f[0]),escape_seconds=d['escape_seconds'],seconds_after_branch=d['seconds']-d['branch_seconds'],reentries=d['reentries'],all_sensors_present=True,matched_initial_state=True)
        cases.append(item);manifests[role].append(dict(case_id=item['case_id'],path=source['path'],sha256=sha(source['path']),role=item['role'],spawn=d['spawn'],rows=len(rr),original_outcome=current['outcome'],replaced_fast_teacher=role==0 and selected['label']!='current'))
        groups[role].append(dict(z=torch.tanh(x),action=action,episode=np.full(len(rr),index),spawn=np.full(len(rr),d['spawn']),case=[item['case_id']]*len(rr)))
        if role==0 and selected['label']!='current':
            alt=read(selected['path']);ar=next(r for r in alt['rows'] if r['phase']=='model_recovery');cr=rr[0]
            diff=np.linalg.norm(np.array(ar['applied_movement'])-np.array(cr['applied_movement']));obsmax=max(np.max(abs(np.array(u)-np.array(v))) for u,v in zip(ar['observations'],cr['observations']))
            first_conflicts.append(dict(case_id=item['case_id'],spawn=d['spawn'],observation_max_difference=float(obsmax),applied_action_difference=float(diff),current_success=True,alternate_success=alt['outcome']=='Goal'))
        print('Audited',index+1,'/48',flush=True) if index%12==11 else None
    assert len(manifests[0])==31 and len(manifests[1])==17
    save(R/'protect31-manifest.json',manifests[0]);save(R/'repair17-manifest.json',manifests[1]);save(R/'case-audit.json',cases)
    def stack(role):
        return {k:(torch.cat([v[k] for v in groups[role]]) if k=='z' else np.concatenate([v[k] for v in groups[role]])) for k in ['z','action','episode','spawn','case']}
    prot,repair=stack(0),stack(1);a=np.load('Diagnostics/IsolatedRecovery/train.npz');mask=a['kind']==0
    normalz=torch.tanh(torch.tensor(a['features'][mask]));normalact=applied_movement(torch.tensor(a['base'][mask])).numpy()
    refs=torch.cat([normalz,prot['z']]);refact=np.concatenate([normalact,prot['action']]);refcase=np.concatenate([np.full(len(normalz),'normal-train'),prot['case']])
    dist,ix=nearest(repair['z'],refs);delta=np.linalg.norm(repair['action']-refact[ix],axis=1)
    dd,ii=nearest(repair['z'],repair['z'],repair['episode'],repair['episode']);ad=np.linalg.norm(repair['action']-repair['action'][ii],axis=1)
    conflicts={}
    for name,distance,change,other in [('repair_vs_protect',dist,delta,refcase[ix]),('repair_vs_other_repair',dd,ad,repair['case'][ii])]:
        rows=[]
        for limit in [.005,.01,.02]:
            hit=(distance<=limit)&(change>.25);rows.append(dict(feature_rms_limit=limit,action_difference_threshold=.25,rows=int(hit.sum()),cases=int(len(np.unique(repair['case'][hit])))))
        idx=np.flatnonzero((distance<=.01)&(change>.25));idx=sorted(idx,key=lambda k:float(change[k]),reverse=True)[:12]
        conflicts[name]=dict(thresholds=rows,examples=[dict(case=str(repair['case'][j]),other_case=str(other[j]),feature_rms=float(distance[j]),action_difference=float(change[j])) for j in idx],interpretation='Nearby frozen features, not proof of identical raw observations or irreconcilable labels.')
    save(R/'conflicts.json',dict(nearest=conflicts,same_branch_teacher_replacements=first_conflicts))
    perstart=[]
    for s in range(1,9):
        cc=[c for c in cases if c['spawn']==s and c['role']=='repair'];perstart.append(dict(spawn=s,protect_cases=sum(c['spawn']==s and c['role']=='protect' for c in cases),repair_cases=len(cc),repair_rows=sum(c['rows'] for c in cc),blocked=sum(c['blocked'] for c in cc),unrepresentable=sum(c['unrepresentable'] for c in cc),unrepresentable_even_full_gate=sum(c['unrepresentable_even_full_gate'] for c in cc),first_2sec_rows=sum(c['first_2sec_rows'] for c in cc),first_2sec_blocked=sum(c['first_2sec_blocked'] for c in cc),first_2sec_unrepresentable=sum(c['first_2sec_unrepresentable'] for c in cc)))
    assert all(sha(k)==v for k,v in protected.items())
    report=dict(training_updates=0,unity_runs=0,environment_changes=0,models_and_training_data_unchanged=True,validation_used=False,final20_read=False,new_adversarial_cases_used=False,protect_cases=31,repair_cases=17,per_start=perstart,conflicts=conflicts,replaced_same_branch=first_conflicts,feasibility_interpretation='Exact teacher movement command reachability under current closed residual box, NOT physical escape feasibility. Different successful actions may exist.',thresholds=dict(zero_gate=1e-7,weak_gate=.01,action_feasibility_tolerance=1e-5,near_features=.01,conflict_action_difference=.25))
    save(R/'summary.json',report);print(json.dumps(dict(per_start=perstart,conflicts={k:v['thresholds'] for k,v in conflicts.items()},same_branch_replacements=first_conflicts),indent=2))

def failure_coverage():
    p=build();p.actor.load_state_dict(torch.load('Diagnostics/IsolatedRecovery/initial.pt',weights_only=False)['Policy']);mu=p.actor.action_model._continuous_distribution.mu
    audit=read('Diagnostics/ScopedReplay/data-audit.json');cur={s['case_id']:s for s in audit['teacher_stats'] if s['split']=='train' and s['label']=='current'};results=[]
    cached=np.load('Diagnostics/IsolatedRecovery/train.npz');allz=torch.tanh(torch.tensor(cached['features']));all_recovery_z=allz[cached['kind']==1]
    for entry in read(R/'repair17-manifest.json'):
        d=read(cur[entry['case_id']]['path']);rr=d['rows'];ix=next(i for i,r in enumerate(rr) if r['phase']=='model_recovery');pos=np.array([r['position'] for r in rr]);stall=None
        for j in range(ix+20,len(rr)):
            if np.max(np.linalg.norm(pos[j-20:j+1]-pos[j],axis=1))<.1 and np.linalg.norm(rr[j]['action'])>.05:stall=j;break
        pick=stall if stall is not None else max(ix,len(rr)-50);r=rr[pick]
        obs=[torch.tensor(np.array([r['observations'][k]]),dtype=torch.float32) for k in [0,1]];x,_=features(p,obs)
        td=read(entry['path']);tr=[r for r in td['rows'] if r['phase']=='model_recovery'];tx=[]
        for j in range(0,len(tr),256):
            xx,_=features(p,[torch.tensor(np.array([r['observations'][k] for r in tr[j:j+256]]),dtype=torch.float32) for k in [0,1]]);tx.append(xx)
        tx=torch.cat(tx);dist,ids=nearest(torch.tanh(x),torch.tanh(tx));near=tr[int(ids[0])]
        with torch.no_grad():gate=float(mu.gate(x)[0,0])
        item=dict(case_id=entry['case_id'],spawn=d['spawn'],failure_source=cur[entry['case_id']]['path'],failure_outcome=d['outcome'],full_sensors_present=all([len(o) for o in row['observations']]==[250,242] for row in rr),diagnostic='first_2second_stall' if stall is not None else '5seconds_before_terminal_no_stall_detected',decision=r['decision'],time=r['t'],seconds_after_existing_demo_start=r['t']-d['branch_seconds'],position=r['position'],velocity=r['velocity'],contacts=sorted(set(c['name'] for c in r['contacts'])),recovery_gate=gate,nearest_same_case_success_feature_rms=float(dist[0]),nearest_success_time=near['t'],nearest_raw_observation_max_error=max(float(np.max(abs(np.array(a)-np.array(b)))) for a,b in zip(r['observations'],near['observations'])),has_demo_started_at_this_failure_state=False)
        da,_=nearest(torch.tanh(x),allz);dr,_=nearest(torch.tanh(x),all_recovery_z)
        item.update(nearest_all_existing_train_feature_rms=float(da[0]),nearest_all_existing_recovery_feature_rms=float(dr[0]))
        results.append(item)
    save(R/'failure-coverage.json',results);print(json.dumps(results,indent=2))

def finish():
    s=read(R/'summary.json');cs=read(R/'case-audit.json');fs=read(R/'failure-coverage.json');rows=s['per_start']
    totals={k:sum(x[k] for x in rows) for k in ['repair_rows','blocked','unrepresentable','unrepresentable_even_full_gate','first_2sec_rows','first_2sec_blocked','first_2sec_unrepresentable']}
    needs=[]
    for x in fs:
        needs.append(dict(case_id=x['case_id'],spawn=x['spawn'],priority='first' if x['spawn'] in [1,3,4,6] else 'next',source=x['failure_source'],decision=x['decision'],time=x['time'],state_type=x['diagnostic'],needed='Successful escape from this already recorded state, followed by stable progress and goal; record full sensors, actual actions, contacts, velocity and outcome.',existing_failure_record_complete=x['full_sensors_present'],new_perturbation_required=False,collection_performed=False))
    save(R/'additional-demo-checklist.json',needs)
    s.update(totals=totals,additional_information_from_user_required=False,additional_demo_needed_for_late_failure_coverage=True,late_failure_states=17,late_failure_states_with_all_sensors=sum(x['full_sensors_present'] for x in fs),training_ready=False,reason='Split manifests ready; gate/target mismatch and late-failure demonstration coverage remain unresolved.')
    save(R/'summary.json',s)
    lines=['복구 학습 준비 점검 결과','학습 업데이트0, Unity 실행0, 테스트 환경 변경0. 기존 모델/학습 자료 변경 없음. 검증 자료/최종20상태/새 교란64자료 미사용.',
    '판정: 학습 재개 전 목표와 활성화 범위를 수정할 근거는 충분하다. 사용자에게 추가 과제정보/설정정보를 받을 필요는 없다. 하지만 이미 정체·배회가 발생한 상태에서 탈출하는 성공 시연은 현재 학습 자료에 부족하다.',
    '', '1. 자료 역할 분리','protect31-manifest.json: 기존 모델도 성공한31개에서 기존 모델의 실제 성공 행동을 유지. 더 빠른 대체 교사 목표19개는 보호 목표로 사용하지 않음.',
    'repair17-manifest.json: 기존 모델이 실패한17개에서 성공 교사의 복구 시연을 개선 대상으로 지정. 센서250+242, 행동, 잡음0, 시작상태 일치 확인. 실행 학습 데이터는 아직 교체하지 않았으며 참조 목록만 분리함.',
    '', '2. 보정 표현 가능성',
    f'교사 이동 명령{totals["repair_rows"]}개 중 현재 활성도/축별최대0.3 보정/축클립/길이클립을 적용하면{totals["unrepresentable"]}개({totals["unrepresentable"]/totals["repair_rows"]:.1%})를 동일하게 표현할 수 없다.',
    f'완전 비활성{totals["blocked"]}개. 활성도를1로 가정해도 표현 불가능한 명령{totals["unrepresentable_even_full_gate"]}개. 첫2초는{totals["first_2sec_unrepresentable"]}/{totals["first_2sec_rows"]}개가 표현 불가능하다.',
    '이 결과는 시연 명령의 표현 가능성 점검이다. 다른 행동으로 탈출할 가능성이나 실제 물리 탈출의 불가능성을 증명하지 않는다. tanh의 닫힌 상한을 허용한 낙관적 판정이다.',
    '시작점 | 유지사례 | 개선사례 | 개선행 | 비활성 | 동일명령 불가 | 최대활성에서도 불가']
    lines += [f'{x["spawn"]} | {x["protect_cases"]} | {x["repair_cases"]} | {x["repair_rows"]} | {x["blocked"]} | {x["unrepresentable"]} | {x["unrepresentable_even_full_gate"]}' for x in rows]
    lines+=['', '3. 행동 충돌',
    '기존 성공을 대체한19개 교사의 분기 첫 관측을 비교하면 거의 동일 관측에서 행동 차이0.25를 넘는 사례가4개(1·3·6번)에 존재한다. 최대 차이1.034. 양쪽 모두 Goal이므로 대체 교사가 틀렸다는 뜻이 아니라 성공 유지와 더 빠른 행동 모방이라는 목표가 충돌함을 뜻한다.',
    '31/17을 분리한 뒤 실패개선 시연의 가장 가까운 보호/다른개선 시연을 비교한 범위에서는 특징RMS0.005~0.02, 행동차이0.25 기준의 큰 근접 충돌이 검출되지 않았다. 전체 가능한 상태/이력에서 충돌이 없다는 증명은 아니다.',
    '', '4. 추가 자료가 필요한 부분',
    '현재 선택된17개 성공 시연은 기존 실패 분기 시점부터 골에 도달한다. 실제 실패 궤적에서 그보다 뒤에 발생한 정체/종료직전 상태17개를 별도로 조사했다. 8개는2초 정체 조건,9개는 해당 조건 미검출로 종료5초 전을 대표 상태로 사용했다. 미검출9개를 전부 배회로 단정하지 않는다.',
    f'대표17개와 현재 전체 학습 관측 사이의 최소 특징RMS는{min(x["nearest_all_existing_train_feature_rms"] for x in fs):.4f}~{max(x["nearest_all_existing_train_feature_rms"] for x in fs):.4f}로, 점검의근접기준0.02 밖이다. 현재 학습 풀의 coverage gap이며 보관된 모든 과거 자료를 검색한 결과는 아니다.',
    '우선1·3·4·6번: 개선 사례가 각각1개뿐이므로 다른 진입각/진행 이력을 가진 기존 실패 기록에서 탈출~안정복귀~골 성공 자료를 보강한다. 나머지도 체크리스트17개 상태를 기준으로 재사용 가능한 과거 성공 기록을 먼저 확인한다.',
    '부족한 것은 단순 동영상이 아니라 전체 센서·실제 행동·속도·접촉·시간·성공 결과가 함께 있는 상태-행동 시연이다. 기존 실패 기록 자체는17개 모두 센서가 있어 원인을 찾기 위한 사용자 재녹화는 필요 없다.',
    '새 장애물/잡음/맵 변경은 필요 없다. 기존 실패 상태를 기준으로 수집하며 검증 상태를 학습으로 옮기지 않는다. 현재 턴에서는 수집/재생/학습을 하지 않았다.',
    '', '권장 순서: 목표31/17 분리 적용 → 막힌 복구 명령을 표현할 수 있는 활성화/보정 구조 점검 → 기존 기록에서 후기 실패 탈출 시연 확보 → 기존 정상64/복구16 조건의 보호 검증 → 그 이후 제한 학습.']
    (R/'report-ko.txt').write_text('\n'.join(lines),encoding='utf8')
    hashes=read('Diagnostics/IsolatedRecovery/protocol.json')['hashes'];assert all(sha(k)==v for k,v in hashes.items())
    print('Saved readiness report and17-case collection checklist; no training or Unity runs.')

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='failure':failure_coverage()
    elif len(sys.argv)>1 and sys.argv[1]=='finish':finish()
    else:main()
