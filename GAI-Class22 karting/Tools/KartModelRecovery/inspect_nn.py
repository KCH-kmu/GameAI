import struct, json, pathlib
p=pathlib.Path(__file__).resolve().parents[2]/'Assets/Karting/Prefabs/AI/KartClassic_NeuralNetwork.nn'
f=p.open('rb')
def read(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def ints(): return [read('i') for _ in range(read('i'))]
def string(): return f.read(read('i')).decode('utf8')
def strings(): return [string() for _ in range(read('i'))]
version=read('q'); inputs=[(string(),ints()) for _ in range(read('i'))]; outputs=strings()
memories=[(ints(),string(),string()) for _ in range(read('i'))]
layers=[]
for _ in range(read('i')):
    l=dict(name=string(),type=read('i'),activation=read('i'))
    ints(); ints()
    for k in ['pad','stride','pool']: l[k]=ints()
    l.update(axis=read('i'),alpha=read('f'),beta=read('f'))
    ints(); l['inputs']=strings()
    l['datasets']=[dict(name=string(),shape=ints(),offset=read('q'),itemsize=read('i'),length=read('i')) for _ in range(read('i'))]
    layers.append(l)
weight_start=f.tell()
if __name__=='__main__': print(json.dumps(dict(version=version,inputs=inputs,outputs=outputs,memories=memories,layers=layers,weight_start=weight_start),indent=2))
