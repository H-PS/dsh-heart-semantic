"""Offline S87 frozen comparisons. Scoring begins only after every contender exits."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time,subprocess
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pins():
    obj=json.loads(Path('delivery87/freeze.json').read_bytes())
    for path,h in obj['files'].items():
        if sha(path)!=h:raise ValueError('freeze drift '+path)
    return obj
def run(*args):
    t=time.perf_counter()
    subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=root,stdout=subprocess.DEVNULL,
        check=True,timeout=1200,stdin=subprocess.DEVNULL)
    return round(time.perf_counter()-t,3)
def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()]
def predicate(rows,refs,domain):
    got=set(); truth=set()
    for i,(r,g) in enumerate(zip(rows,refs,strict=True)):
        if domain!=g['domain']: continue
        for s,line in [(got,r),(truth,g)]:
            s.update((i,*t['predicate']) for t in line['triples'])
    tp=len(got&truth)
    return {'tp':tp,'fp':len(got-truth),'fn':len(truth-got),'f1':2*tp/max(1,len(got)+len(truth))}
def main():
    ap=argparse.ArgumentParser()
    for key in ['input','gold','out']:ap.add_argument('--'+key,type=Path,required=True)
    args=ap.parse_args()
    out=args.out.resolve()
    if not out.is_relative_to(root/'tmp'):raise ValueError('output must be a fresh tmp subdirectory')
    freeze=pins()
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
        HOME=str(out),USERPROFILE=str(out),TEMP=str(out),TMP=str(out),TMPDIR=str(out),QQ_BRIDGE_TEST_LIVE='0')
    src=args.input.resolve()
    inp=sha(src)
    times={}
    def pred(name):return out/(name+'.jsonl')
    for name,cli in [('s85','lab85/predict85.py'),('strict','strict86/predict.py'),('event','event87/predict.py')]:
        times[name]=run(cli,'--input',src,'--output',pred(name))
    for base in ['s85','strict','event']:
        for label,cli,extra in [('causal','causal86/rerank.py',[]),*[
            (k,'link87/rerank.py',['--model',m]) for k,m in freeze['models'].items()]]:
            name=base+'_'+label
            times[name]=run(cli,'--input',src,'--base',pred(base),'--output',pred(name),*extra)
    pins()
    if sha(src)!=inp:raise ValueError('data drift')
    refs=read(args.gold)
    summary=dict(input_sha256=inp,gold_sha256=sha(args.gold),arms={})
    for name,t in times.items():
        report=out/(name+'.json')
        run('audit85/score85.py','--input',src,'--gold',args.gold,'--predictions',pred(name),'--json-out',report)
        r=json.loads(report.read_bytes())
        arm=dict(stage_seconds=t,pred_sha256=sha(pred(name)),overall=r['overall'],by_domain=r['by_domain'])
        for d,v in arm['by_domain'].items():
            if v['dialogues']:
                v['predicate']=predicate(read(pred(name)),refs,d)
                print(name,d,*(round(a['f1'],4) for a in [v['predicate'],v['triple_metrics'],v['complete_event']]),
                      v['historical_roles']['cross_turn_resolved']['tp'],v['false_positives']['empty_turn_pred_triples'])
        summary['arms'][name]=arm
    if sha(args.gold)!=summary['gold_sha256']:raise ValueError('gold drift')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=='__main__':main()
