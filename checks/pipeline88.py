"""Offline S88 comparison. No evaluation labels are read by this entry point."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess
from replay87 import root,sha,pins
from bench85 import tree_memory

def validate(src,out):
    src=src.resolve(strict=True)
    out=out.resolve()
    if not src.is_file() or not out.is_relative_to(root/'tmp') or out==root/'tmp':
        raise ValueError('specify a file and a new folder below tmp')
    if out.exists():raise FileExistsError(out)
    return out

def verify(files):
    if not files:raise ValueError('empty freeze')
    for name,h in files.items():
        if sha(name)!=h:raise ValueError('drift '+name)

def measure(*args):
    start=time.perf_counter()
    peak=0
    with subprocess.Popen([sys.executable,'-B','-X','utf8',*args],cwd=root,stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL) as p:
        while p.poll() is None:
            peak=max(peak,tree_memory(p.pid)['working_set'])
            time.sleep(.04)
        if p.returncode:raise subprocess.CalledProcessError(p.returncode,args)
    return dict(wall_s=round(time.perf_counter()-start,4),sampled_tree_ws_mib=round(peak/1048576,2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--compare',action='store_true')
    a=parser.parse_args()
    out=validate(a.input,a.out)
    source=a.input.resolve()
    inp=sha(source)
    models=pins()['models']
    freeze=json.loads(Path('delivery88/freeze.json').read_bytes())
    verify(freeze)
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
        HOME=str(out),USERPROFILE=str(out),TEMP=str(out),TMP=str(out),TMPDIR=str(out),QQ_BRIDGE_TEST_LIVE='0')
    base=out/'event.jsonl'
    result={'input':inp,'freeze':sha('delivery88/freeze.json'),'stages':{}}
    stages=result['stages']
    stages['event']=measure('event87/predict.py','--input',source,'--output',base)
    common=['--input',source,'--base',base]
    if a.compare:
        stages['s87']=measure('link87/rerank.py',*common,'--model',models['plus'],'--output',out/'s87.jsonl')
        stages['rule']=measure('joint88/run.py',*common,'--model',models['plus'],'--output',out/'rule.jsonl','--sidecar',out/'rule-facts.jsonl')
    stages['s88']=measure('joint88/run.py',*common,'--model','fit88/model.json','--output',out/'s88.jsonl','--sidecar',out/'facts.jsonl')
    verify(freeze)
    pins()
    if sha(source)!=inp:raise ValueError('input changed')
    result['outputs']={p.name:sha(p) for p in out.glob('*.jsonl')}
    with (out/'run.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(stages))

if __name__=='__main__':main()
