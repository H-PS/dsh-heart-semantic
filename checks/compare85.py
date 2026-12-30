"""Fixed three-arm replay. Predictors never receive the reference annotations."""
from pathlib import Path
import os,sys,json,hashlib,subprocess
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
pins=json.loads(Path('release/semantic-freeze.json').read_bytes())
for p,h in pins.items():
    if sha(p)!=h:raise ValueError('drift '+p)
out=Path(sys.argv[1]).resolve()
if not out.is_relative_to(root/'tmp'): raise ValueError('use tmp/ and a fresh directory')
out.mkdir(parents=True,exist_ok=False)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TEMP=str(out),TMP=str(out),TMPDIR=str(out))
source='audit85/input.jsonl'
def run(*args):
    subprocess.run([sys.executable,'-B','-X','utf8',*args],check=True,stdout=subprocess.DEVNULL)
run('lab85/predict85.py','--input',source,'--output',out/'s85.jsonl')
sys.path.insert(0,str(root/'lab85'))
import predict85 as P
dialogs=[P.validate_input_row(json.loads(l)) for l in Path(source).read_text(encoding='utf8').splitlines()]
model=P.load_frozen_model()
store=P.FeatureStore()
store.ensure([piece for turns in dialogs for t in turns for _,piece in P.chunks(t['text'])])
for name,bind in [('s84',False),('binder',True)]:
    with (out/(name+'.jsonl')).open('x',encoding='utf8') as f:
        for turns in dialogs:
            pred=P.predict_dialogue(turns,store,model,threshold=0.5,max_frames=1,use_binder=bind)
            print(json.dumps(pred,ensure_ascii=False),file=f)
for name in ['s84','binder','s85']:
    run('audit85/score85.py','--predictions',out/(name+'.jsonl'),'--json-out',out/(name+'.json'))
    print(name,sha(out/(name+'.jsonl')))
