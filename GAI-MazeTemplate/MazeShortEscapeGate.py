"""Mandatory physical pre-training gate; offline BC loss cannot certify escape."""
import json,hashlib
from pathlib import Path

REPORT=Path('Diagnostics/RecoveryGate/short-gate.json')
REQUIRED={(2,'loop'),(4,'wall_stall'),(5,'loop'),(6,'wall_stall')}
def confirmed_escape(outcome,elapsed,escape_seconds,horizon):
    # A real terminal goal must not be mislabeled as failed recovery merely
    # because no further two-second outside-region dwell can be recorded.
    return bool((outcome=='Goal' and 0<=elapsed<=horizon) or escape_seconds+2<=horizon)
def assess(cases):
    reasons=[];coverage={(r['spawn'],r['kind']) for r in cases};ids=[r['id'] for r in cases]
    if len(ids)!=len(set(ids)):reasons.append('duplicate_case_mode')
    for start,kind in sorted(REQUIRED-coverage):reasons.append(f'missing_development_type:{start}:{kind}')
    for mode in ['fixed','low','high']:
        for start in [2,4,5,6]:
            if not any(r['mode']==mode and r['spawn']==start for r in cases):reasons.append(f'missing_cohort:{start}:{mode}')
        for start,kind in sorted(REQUIRED):
            if not any(r['mode']==mode and r['spawn']==start and r['kind']==kind for r in cases):reasons.append(f'missing_type_mode:{start}:{kind}:{mode}')
    for r in cases:
        if r.get('partition')!='development' or not r.get('verified') or r.get('teacher'):reasons.append('invalid_evidence:'+r['id']);continue
        a,b=r['before'],r['after']
        if a['goal'] and not b['goal']:reasons.append('lost_goal:'+r['id'])
        if b['falls']>a['falls'] or b['timeouts']>a['timeouts']:reasons.append('safety_regressed:'+r['id'])
        for horizon in [5,10]:
            if a[f'escape_{horizon}s'] and not b[f'escape_{horizon}s']:reasons.append(f'escape_{horizon}s_regressed:'+r['id'])
            for metric in ['wall_stall_seconds','loop_seconds']:
                if b[f'{metric}_{horizon}']>a[f'{metric}_{horizon}']+.5:reasons.append(f'{metric}_{horizon}_regressed:'+r['id'])
        if b['reentries']>a['reentries']:reasons.append('reentry_regressed:'+r['id'])
        if a['goal'] and b['goal'] and b['normalized_time']>a['normalized_time']+.02:reasons.append('arrival_regressed:'+r['id'])
        if r['kind'] in ['wall_stall','loop'] and (not b['escape_10s'] or not b['goal']):reasons.append('recovery_not_demonstrated:'+r['id'])
    return dict(passed=not reasons,reasons=reasons,cases=len(cases),scope='Necessary pre-training gate only; full eight-start rollout preservation is separately required.')

def require_short_escape_gate(path=REPORT):
    path=Path(path)
    if not path.exists():raise RuntimeError('Mandatory physical short-escape evidence missing; no training permitted')
    report=json.loads(path.read_text(encoding='utf-8'))
    if not report.get('passed') or not assess(report.get('cases',[]))['passed']:raise RuntimeError('Mandatory physical short-escape gate failed; no training permitted')
    bindings=report.get('bindings',{})
    required={'MazeShortEscapeGate.py','MazeRecoveryUpdates.py','MazeMatchedTraining.py','MazePolicyRecoveryData.py','Demonstrations/PolicyRecovery/manifest.json','Diagnostics/RecoveryGate/split-manifest.json','Assets/AIG-Works/MazeProject/Models/MazeFiniteRaw_before.onnx','Assets/AIG-Works/MazeProject/Models/MazeFiniteRaw_candidate.onnx'}
    required|={'TrainMazeMatchedRecovery.py','MazeProtectedRecovery.py','MazeFiniteRecovery.py','MazeExactBudget.py','results/MazeOrbitStable_01/MazePurePolicy/checkpoint.pt','Assets/AIG-Works/MazeProject/Scripts/FP_0000000_Agent.cs','Assets/AIG-Works/MazeProject/Scripts/MazeMatchedRecovery.cs'}
    required.add('MazeContactRecovery.py')
    if not required<=set(bindings):raise RuntimeError('Incomplete short-escape source/model/data binding')
    for name,digest in bindings.items():
        p=Path(name)
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise RuntimeError('Stale short-escape evidence: '+name)
    return report
