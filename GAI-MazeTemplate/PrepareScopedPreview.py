"""Package the already validated deterministic policy for normal Agent inference."""
import json,hashlib
from pathlib import Path
import numpy as np,onnx
from onnx.reference import ReferenceEvaluator
R=Path('Diagnostics/ScopedPreview');R.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source='Assets/AIG-Works/MazeProject/Models/MazeScoped_dense.onnx'
dest='Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx'
scene='Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveredPreview.unity'
old='Assets/AIG-Works/MazeProject/Models/MazeHuman80kRecovered.onnx'
summary=json.loads(Path('Diagnostics/ScopedCorrection/summary.json').read_text());assert summary['confirmation']['passed'] and summary['final_candidate']=='dense'
m=onnx.load(source);div=next(n for n in m.graph.node if 'deterministic_continuous_actions' in n.output)
clip=next(n for n in m.graph.node if n.op_type=='Clip' and n.input[0]==div.input[0]);attrs={a.name:onnx.helper.get_attribute_value(a) for a in clip.attribute};assert attrs['min']==-3 and attrs['max']==3
div.input[0]=clip.output[0];onnx.checker.check_model(m);onnx.save(m,dest)
# Restore the serializer's standard clip-before-/3: no learned tensor changed.
raw=ReferenceEvaluator(onnx.utils.Extractor(onnx.load(source)).extract_model(['obs_0','obs_1'],['deterministic_continuous_actions']))
pack=ReferenceEvaluator(onnx.utils.Extractor(m).extract_model(['obs_0','obs_1'],['deterministic_continuous_actions']))
a=np.load('Diagnostics/ScopedCorrection/source.npz');ix=np.linspace(0,len(a['spawn'])-1,256,dtype=int);inputs={'obs_0':a['rays'][ix],'obs_1':a['vec'][ix]}
x=raw.run(['deterministic_continuous_actions'],inputs)[0];y=pack.run(['deterministic_continuous_actions'],inputs)[0];error=float(np.max(np.abs(y-np.clip(x,-1,1))));assert error<2e-6
assert len(m.graph.initializer)==len(onnx.load(source).graph.initializer)
original=onnx.load(source);assert all(x.SerializeToString()==y.SerializeToString() for x,y in zip(original.graph.initializer,m.graph.initializer))
manifest=dict(source=source,preview_model=dest,source_sha256=sha(source),preview_sha256=sha(dest),original_scene=scene,original_scene_sha256=sha(scene),original_model=old,original_model_sha256=sha(old),training_steps=0,optimizer_updates=0,learned_tensors_unchanged=True,deterministic_output_test_rows=len(ix),max_output_error=error,change='Restore original serializer Clip[-3,3] before division by3, equal to diagnostic component clamp[-1,1].')
(R/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
