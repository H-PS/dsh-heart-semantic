"""Use causal reranker on frozen S85 prediction files, without rerunning encoder."""
from pathlib import Path
import hashlib,json,os,sys,subprocess
os.chdir(Path(__file__).resolve().parents[1])
folder=Path(sys.argv[1]).resolve()
if not folder.is_relative_to(Path('tmp').resolve()):raise ValueError('choose tmp/fresh-dir')
folder.mkdir(exist_ok=False,parents=True)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
for path,h in json.loads(Path('receipts/final-pins.json').read_bytes()).items():
    if sha(path)!=h:raise ValueError('drift '+path)
scores={}
for arm,dir in [('oasst',Path('independent86')),('retention',Path.cwd().parent/'HEART-R7-S85-Local/audit85')]:
    first=json.loads(Path('receipts',arm+'.json').read_bytes())
    src,gold=dir/'input.jsonl',dir/'gold.jsonl'
    base=Path('tmp',arm,'s85.jsonl')
    if sha(src)!=first['input_sha256'] or sha(gold)!=first['gold_sha256'] or sha(base)!=first['arms']['s85']['pred_sha256']:
        raise ValueError('wrong data or base')
    pred=folder/(arm+'.jsonl')
    score=folder/(arm+'.json')
    subprocess.run([sys.executable,'-B','causal86/rerank.py','--input',src,'--base',base,'--output',pred],check=True)
    subprocess.run([sys.executable,'-B','audit85/score85.py','--input',src,'--gold',gold,'--predictions',pred,'--json-out',score],stdout=subprocess.DEVNULL,check=True)
    data=json.loads(score.read_bytes())
    scores[arm]=data
    for domain,v in data['by_domain'].items():
        if v['dialogues']:print(arm,domain,v['triple_metrics']['f1'],v['complete_event']['f1'],v['historical_roles']['cross_turn_resolved']['tp'])
(folder/'summary.json').write_text(json.dumps(scores,indent=2),encoding='utf8')
