"""Strict and causal pipeline, fixed post-review replay on previously scored controls."""
from pathlib import Path
import argparse,json,os,subprocess,sys,hashlib,time
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_pins():
    for p,h in json.loads(Path('receipts/final-pins.json').read_bytes()).items():
        if sha(p)!=h:raise ValueError('pin mismatch '+p)
def call(*args):
    start=time.perf_counter()
    subprocess.run([sys.executable,'-B','-X','utf8',*args],check=True,timeout=1200,stdout=subprocess.DEVNULL)
    return round(time.perf_counter()-start,3)
def main():
    parser=argparse.ArgumentParser()
    for flag in ('input','gold','out'):
        parser.add_argument('--'+flag,required=True,type=Path)
    a=parser.parse_args()
    out=a.out.resolve()
    if not out.is_relative_to(root/'tmp'):raise ValueError('write below tmp/')
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(TMP=str(out),TEMP=str(out),TMPDIR=str(out),HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',QQ_BRIDGE_TEST_LIVE='0',PYTHONDONTWRITEBYTECODE='1')
    check_pins()
    base=out/'strict.jsonl'
    final=out/'causal.jsonl'
    scores={'input_sha256':sha(a.input),'gold_sha256':sha(a.gold)}
    scores['strict_seconds']=call('strict86/predict.py','--input',a.input,'--output',base)
    scores['rerank_seconds']=call('causal86/rerank.py','--input',a.input,'--base',base,'--output',final)
    check_pins()
    for path in (base,final):
        result=out/(path.stem+'.json')
        call('audit85/score85.py','--input',a.input,'--gold',a.gold,'--predictions',path,'--json-out',result)
        r=json.loads(result.read_bytes())
        scores[path.stem]={'prediction_sha256':sha(path),'overall':r['overall'],'by_domain':r['by_domain']}
        for domain,m in r['by_domain'].items():
            if m['dialogues']:
                print(path.stem,domain,m['triple_metrics']['f1'],m['complete_event']['f1'],
                      m['historical_roles']['cross_turn_resolved']['tp'])
    if scores['input_sha256']!=sha(a.input) or scores['gold_sha256']!=sha(a.gold):raise ValueError('data drift')
    (out/'summary.json').write_text(json.dumps(scores,indent=2),encoding='utf8')
if __name__=='__main__':main()
