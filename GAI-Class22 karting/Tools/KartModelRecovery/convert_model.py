"""Preserve Karting Microgame's trained weights; adapt Barracuda v16 to ML-Agents v3 ONNX."""
import sys, pathlib, hashlib, json
sys.path.insert(0,str(pathlib.Path(__file__).parent/'python-libs'))
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as ort
from inspect_nn import p, layers, weight_start, version
assert version == 16
raw=p.read_bytes(); weights=np.frombuffer(raw,dtype='<f4',offset=weight_start)
nodes=[]; init=[]; values={}
def constant(name,value):
    value=np.asarray(value); init.append(nh.from_array(value,name)); return name
for l in layers:
    for d in l['datasets']:
        a=weights[d['offset']:d['offset']+d['length']].copy()
        if l['type']==1: a=a.reshape(d['shape'][0],d['shape'][3]) if d is l['datasets'][0] else a
        values[d['name']]=a
        constant(d['name'],a)
for l in layers:
    name=l['name']; ins=l['inputs']; typ=l['type']; act=l['activation']
    if typ==255: continue
    if typ==1:
        nodes.append(h.make_node('Gemm',ins+[d['name'] for d in l['datasets']],[name]))
    elif typ==50:
        if act==9:
            nodes.extend([h.make_node('Sigmoid',ins,[name+'_sig']),h.make_node('Mul',[ins[0],name+'_sig'],[name])])
        else:
            op={0:'Identity',2:'Softmax',114:'Log'}[act]
            nodes.append(h.make_node(op,ins,[name],**({'axis':1} if act==2 else {})))
    elif typ==211:
        args=[constant(name+'_start',np.array([l['pad'][-1]],np.int64)),constant(name+'_end',np.array([l['pool'][-1]],np.int64)),constant(name+'_axis',np.array([1],np.int64))]
        nodes.append(h.make_node('Slice',ins+args,[name]))
    elif typ==128:
        axis=constant(name+'_axis',np.array([1],np.int64))
        nodes.append(h.make_node('ReduceSum',[ins[0],axis],[name],keepdims=1))
    else:
        op={100:'Add',102:'Mul',103:'Div',210:'Concat'}[typ]
        nodes.append(h.make_node(op,ins,[name],**({'axis':1} if typ==210 else {})))
# Preserve stochastic sampling of the original two 3-choice action branches.
for i,logp in enumerate(['policy_1/Log_2','policy_1/Log_3']):
    nodes.append(h.make_node('Multinomial',[logp],[f'sample{i}'],dtype=T.INT32,sample_size=1))
    nodes.append(h.make_node('ArgMax',[logp],[f'arg{i}'],axis=1,keepdims=1))
    nodes.append(h.make_node('Cast',[f'arg{i}'],[f'det{i}'],to=T.INT32))
nodes += [h.make_node('Concat',['sample0','sample1'],['discrete_actions'],axis=1),h.make_node('Concat',['det0','det1'],['deterministic_discrete_actions'],axis=1)]
# Replace legacy metadata; inference math and weights stay unchanged.
init=[a for a in init if a.name not in ['version_number','memory_size']]
constant('version_number',np.array([3],np.float32));constant('memory_size',np.array([0],np.float32))
constant('discrete_action_output_shape',np.array([3,3],np.float32))
outputs=[h.make_tensor_value_info(n,T.INT32,['batch',2]) for n in ['discrete_actions','deterministic_discrete_actions']]
outputs += [h.make_tensor_value_info(n,T.FLOAT,[size]) for n,size in [('version_number',1),('memory_size',1),('discrete_action_output_shape',2)]]
outputs += [h.make_tensor_value_info('action',T.FLOAT,['batch',6])]
# v3 uses obs_0; retain the original internal graph name.
nodes.insert(0,h.make_node('Identity',['obs_0'],['vector_observation']))
model=h.make_model(h.make_graph(nodes,'KartClassic original trained policy',[h.make_tensor_value_info('obs_0',T.FLOAT,['batch',48]),h.make_tensor_value_info('action_masks',T.FLOAT,['batch',6])],outputs,init),opset_imports=[h.make_opsetid('',13)],ir_version=8)
model.doc_string='Converted from original KartClassic_NeuralNetwork.nn; original learned weights and masked action probabilities preserved. ML-Agents v3 interface.'
onnx.checker.check_model(model)
out=p.with_name('KartClassic_NeuralNetwork_Compatible.onnx'); onnx.save(model,out)
# Independent numpy evaluation of original Dense/Swish branches and masks.
rng=np.random.default_rng(22); x=rng.uniform(-1,30,(256,48)).astype(np.float32); masks=np.ones((256,6),np.float32)
masks[::3,0]=0; masks[1::3,4]=0
dense=[l for l in layers if l['type']==1]
def fc(x,l): return x@values[l['datasets'][0]['name']]+values[l['datasets'][1]['name']]
z=fc(x,dense[0]); z=z/(1+np.exp(-np.clip(z,-80,80)))
z=fc(z,dense[1]); z=z/(1+np.exp(-np.clip(z,-80,80)))
expected=[]
for i,l in enumerate(dense[2:]):
    v=fc(z,l); v=np.exp(v-v.max(axis=1,keepdims=True)); v/=v.sum(axis=1,keepdims=True)
    eps1=values['policy_1/add/y' if i==0 else 'policy_1/add_1/y']
    eps2=values['policy_1/add_4/y' if i==0 else 'policy_1/add_5/y']
    v=(v+eps1)*masks[:,i*3:i*3+3]; v/=v.sum(axis=1,keepdims=True)
    expected.append(np.log(v+eps2))
expected=np.concatenate(expected,axis=1)
session=ort.InferenceSession(str(out),providers=['CPUExecutionProvider'])
actual=session.run(['action'],{'obs_0':x,'action_masks':masks})[0]
np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=2e-4)
report=dict(source_sha256=hashlib.sha256(raw).hexdigest(),output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),samples=256,max_abs_log_probability_error=float(np.max(np.abs(actual-expected))),weights_preserved=True)
pathlib.Path(__file__).with_name('conversion-validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
