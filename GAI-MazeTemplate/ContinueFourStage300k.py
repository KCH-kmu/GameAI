"""Sequential 12x20k PPO continuation with editor handshake and paired evaluation."""
import json,os,subprocess,sys,time,uuid
from pathlib import Path
R=Path('Diagnostics/FourStagePPO');B=R/'batch'
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
def command(op,i=0):
    uid=uuid.uuid4().hex;save(B/'request.json',dict(id=uid,op=op,round=i));start=time.monotonic()
    while time.monotonic()-start<180:
        if (B/'ack.json').exists():
            a=read(B/'ack.json')
            if a['id']==uid:
                if not a['ok']:raise RuntimeError(a)
                return a
        time.sleep(.5)
    raise TimeoutError('Editor command '+op)
def run(*args):
    p=subprocess.run([sys.executable,'TrainFourStagePPO.py',*map(str,args)],capture_output=True,text=True,encoding='utf8',errors='replace')
    (B/('-'.join(map(str,args))+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf8')
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
def main():
    auth=read(R/'continue-300k.json');assert auth['authorized'] and auth['target_environment_steps']==300000
    assert read('results/MazeFourStagePPO_02/MazePurePolicy/step-audit.json')['accepted_transitions']==60000
    for i in range(4,16):
        save(B/'progress.json',dict(round=i,target=i*20000,phase='preparing'));command('prepare',i)
        env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONIOENCODING']='utf-8'
        with (B/f'train-{i}.log').open('w',encoding='utf8') as log:
            p=subprocess.Popen([sys.executable,'TrainFourStagePPO.py','train',str(i)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',env=env)
            played=False
            for line in p.stdout:
                log.write(line);log.flush()
                if 'Listening on port' in line and not played:
                    command('play',i);played=True;save(B/'progress.json',dict(round=i,target=i*20000,phase='training'))
            code=p.wait()
        command('stop',i)
        if code:raise RuntimeError(f'Training round{i} failed; see log')
        run('checkpoint',i);command('evaluate',i);save(B/'progress.json',dict(round=i,target=i*20000,phase='evaluating'))
        status=Path(f'Diagnostics/TeacherCollection/fourstage-eval-{i}.json.status.json');start=time.monotonic()
        while not status.exists():
            if time.monotonic()-start>600:raise TimeoutError('Evaluation')
            time.sleep(1)
        if read(status)['status']!='complete':raise RuntimeError(read(status))
        run('analyze',i);d=read(R/f'evaluation-{i}.json')
        print(json.dumps(dict(steps=i*20000,goals=d['goals'],falls=d['falls'],seconds=d['seconds'],preserved=d['protection_passed'])),flush=True)
    command('restore');save(B/'progress.json',dict(phase='complete',accepted_steps=300000))
if __name__=='__main__':
    try:main()
    except Exception as e:
        save(B/'failure.json',dict(error=str(e)));raise
