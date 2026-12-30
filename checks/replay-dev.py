"""Recompute kept role triples for frozen heads, discarding entire overlapping dialogs."""
from pathlib import Path
import sys, json, os
from collections import Counter
import numpy as np
S=Path(__file__).resolve().parents[1]/'semantic'
sys.path.insert(0,str(S))
from train_eval import _configure_temp, _sha_file, greedy
_configure_temp()
from core73 import BASE,BASE73,ROOT,SafeRuntime,extract,render,windows,globalkey,rows,native,pins73
from decode73 import forward
from encoder import text_key
from spans.pool75 import propose
from neural import tag75
from eval70 import verify_group

def read(p):
    return json.loads(p.read_bytes())

def score(count):
    t,p,n=count['tp'],count['fp'],count['fn']
    return dict(count,role_f1=2*t/max(1,2*t+p+n))
def replay(folder):
    if pins73()!=read(BASE73/'freeze.json'): raise ValueError('parent drift')
    for f,h in read(S/'freeze.json').items():
        if _sha_file(S/f)!=h: raise ValueError('semantic drift')
    data=folder/'data'
    enc=folder/'encode'
    for f,h in read(data/'export.json')['files'].items():
        if _sha_file(data/f)!=h: raise ValueError('data drift')
    if _sha_file(enc/'features.npz')!=read(enc/'encode.json')['features']['sha256']:
        raise ValueError('encoder cache drift')
    with np.load(data/'train.npz',allow_pickle=False) as pack: train=set(pack['keys'].tolist())
    models={'v75':tag75.load(ROOT/'v75/run/weights.npz'),'s84':tag75.load(S/'weights.npz')}
    link=read(BASE/'model.json')
    link['edges']=read(BASE73/'model.json')['edges']
    rt=SafeRuntime()
    result={}
    for group in ['talkDev','qaDev']:
        d=ROOT/'v70'/group
        verify_group(d)
        inputs=rows(d/'input.jsonl')
        outputs=[]
        with np.load(enc/'features.npz',allow_pickle=False) as features:
            for dialog in inputs:
                rt.task.rt.cache.clear()
                history=dict(general=[],v69=[])
                shared=False
                pred={k:set() for k in models}
                for item,mapping in windows(dialog['turns']):
                    _,_,context,_,_,_=forward(rt,item,mapping,history,link)
                    text=item['turns'][-1]['text']
                    key=text_key(text)
                    shared |= key in train
                    for k,x in [('v75',context.current[0]),('s84',features['f_'+key])]:
                        prob=tag75.predict(models[k],x)
                        for opt in greedy(text,prob,propose(text,prob,24),native):
                            ev=globalkey(tuple((len(mapping)-1,*s) for s in opt),mapping)
                            pred[k].update(extract(render(ev,1)))
                outputs.append((shared,pred))
        gold=rows(d/'gold.jsonl')
        result[group]={}
        for mode in ['original','drop_shared_dialogues']:
            counts={k:Counter() for k in models}
            for g,(shared,pred) in zip(gold,outputs,strict=True):
                if shared and mode!='original':continue
                truth=extract(g['triples'])
                for k,p in pred.items():
                    counts[k].update(dialogues=1,tp=len(p&truth),fp=len(p-truth),fn=len(truth-p))
            result[group][mode]={k:score(v) for k,v in counts.items()}
        report=read(S/'report.json')
        for k,ref in [('v75',report['baseline_v75']),('s84',report)]:
            assert abs(result[group]['original'][k]['role_f1']-ref['metrics'][group]['top_keep']['development_f1'])<1e-9
    return result

if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
