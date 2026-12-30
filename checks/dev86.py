"""Offline combined developer-set diagnostic. Retain the S85 rejection comparator."""
import sys,os,subprocess,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
for p,h in json.loads(Path('receipts/final-pins.json').read_bytes()).items():
    if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise ValueError('drift '+p)
dev=root.parent/'HEART-R7-V66-Local/v70/talkDev'
out=Path(sys.argv[1]).resolve()
if not out.is_relative_to(root/'tmp'):raise ValueError('use tmp')
out.mkdir(parents=True,exist_ok=False)
src=dev/'input.jsonl'
def run(*args):
    subprocess.run([sys.executable,'-B',*args],check=True,stdout=subprocess.DEVNULL,timeout=600)
def read(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def roles(p):
    return {(i,tuple(t['predicate']),t['role'],tuple(t['span'])) for i,r in enumerate(read(p)) for t in r['triples']}
for k,path in [('s85','lab85/predict85.py'),('strict','strict86/predict.py')]:
    base=out/(k+'.jsonl')
    run(path,'--input',src,'--output',base)
    run('causal86/rerank.py','--input',src,'--base',base,'--output',out/(k+'_causal.jsonl'))
gold=roles(dev/'gold.jsonl')
hist={r for r in gold if r[1][0]!=r[3][0]}
report={}
for f in sorted(out.glob('*.jsonl')):
    assert len(read(f))==len(read(src))
    got=roles(f)
    report[f.stem]=dict(tp=len(got&gold),fp=len(got-gold),fn=len(gold-got),f1=2*len(got&gold)/(len(got)+len(gold)),
                         hist_tp=len(got&hist),hist_gold=len(hist))
print(json.dumps(report))
(out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
