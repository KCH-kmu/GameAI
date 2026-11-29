exec(open('audit_bc15_data.py',encoding='utf-8-sig').read().split('obs_errors=[];action_errors=[]')[0])
errors={s:[] for s in [-5,-1,0,1,5]};next_errors=[];old_errors=[]
for i,ep in enumerate(eps):
 rs=traces[i];x=np.array([ob(r) for r in rs]);acts=np.array([[r['actionX'],r['actionZ']] for r in rs])
 for j,p in enumerate(ep[:-1]):
  v=np.array(p.agent_info.observations[0].float_data.data);k=int(((x-v)**2).sum(axis=1).argmin());pa=np.array(p.action_info.continuous_actions)
  for shift in errors:
   if 0<=k+shift<len(rs):errors[shift].append(float(np.max(np.abs(acts[k+shift]-pa))))
  if j+1<len(ep)-1:
   next_errors.append(float(np.max(np.abs(acts[k]-np.array(ep[j+1].action_info.continuous_actions)))))
res={'recorded_action_vs_trace_offset':{str(k):{'n':len(v),'exact_fraction':float(np.mean(np.array(v)<1e-5)),'median_max_abs_error':float(np.median(v))} for k,v in errors.items()},'next_demo_action_vs_current_trace':{'n':len(next_errors),'exact_fraction':float(np.mean(np.array(next_errors)<1e-5)),'median_max_abs_error':float(np.median(next_errors))}}
(root/'action_timing.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
