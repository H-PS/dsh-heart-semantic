"""Score fixed non-generative contenders from raw dialogs. No gold passed to predictors."""
from pathlib import Path
import sys,os,subprocess,hashlib,json,time,argparse
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    pins=json.loads(Path('receipts/frozen.json').read_bytes())
    for f,h in pins.items():
        if sha(f)!=h:raise ValueError(f'changed after freeze: {f}')
def run(*args):
    t=time.perf_counter()
    subprocess.run([sys.executable,'-B','-X','utf8',*args],check=True,
                   cwd=ROOT,stdout=subprocess.DEVNULL,timeout=1200)
    return round(time.perf_counter()-t,3)
def baseline(src,out):
    sys.path.insert(0,str(ROOT/'lab85'))
    import predict85 as P
    dialogs=[P.validate_input_row(json.loads(l)) for l in src.read_text(encoding='utf8').splitlines()]
    model=P.load_frozen_model()
    store=P.FeatureStore()
    store.ensure([piece for turns in dialogs for t in turns for _,piece in P.chunks(t['text'])])
    with out.open('x',encoding='utf8') as f:
        for turns in dialogs:
            print(json.dumps(P.predict_dialogue(turns,store,model,threshold=0.5,max_frames=1,use_binder=False),
                             ensure_ascii=False),file=f)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--input',type=Path,required=True)
    a.add_argument('--gold',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    src=args.input.resolve()
    out=args.out.resolve()
    if not out.is_relative_to(ROOT/'tmp'):raise ValueError('choose a fresh tmp subfolder')
    verify()
    out.mkdir(exist_ok=False,parents=True)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TEMP=str(out),TMP=str(out),TMPDIR=str(out))
    summary={'input_sha256':sha(src),'gold_sha256':sha(args.gold),'arms':{}}
    def pred(name):return out/(name+'.jsonl')
    start=time.perf_counter()
    baseline(src,pred('s84'))
    times={'s84':round(time.perf_counter()-start,3)}
    for name,f in [('s85','lab85/predict85.py'),('joint','model86/predict.py')]:
        times[name]=run(f,'--input',src,'--output',pred(name))
    for arm in ['s84','s85','joint']:
        name=arm+'_rank'
        times[name]=run('rank86/rerank.py','--input',src,'--base',pred(arm),'--output',pred(name))
    verify()
    for name,t in times.items():
        result=out/(name+'.json')
        run('audit85/score85.py','--input',src,'--gold',args.gold,'--predictions',pred(name),'--json-out',result)
        score=json.loads(result.read_bytes())
        entry=dict(stage_seconds=t,pred_sha256=sha(pred(name)),overall=score['overall'],by_domain=score['by_domain'])
        summary['arms'][name]=entry
        print(name,[(k,round(x['triple_metrics']['f1'],4),round(x['complete_event']['f1'],4),
                    x['historical_roles']['cross_turn_resolved']['tp']) for k,x in score['by_domain'].items()])
    if sha(src)!=summary['input_sha256'] or sha(args.gold)!=summary['gold_sha256']:raise ValueError('data drift')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=='__main__': main()
