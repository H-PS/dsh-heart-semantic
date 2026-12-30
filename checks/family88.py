"""Training diagnostic only: S87 topic folds for the new ranking head."""
import sys,json,copy
from pathlib import Path
from historycv87 import FAMILIES
from replay87 import root,sha,read
sys.path.insert(0,str(root/'fit88'))
import train as f
import numpy as np

def test():
    raw=read('tmp/split/input.jsonl')
    gold=read('tmp/split/gold.jsonl')
    upstream=read('tmp/devbase88.jsonl')
    if raw[334:]!=read('approved87/input.jsonl') or gold[334:]!=read('approved87/gold.jsonl'):
        raise ValueError('training alignment')
    if set.union(*FAMILIES.values())!=set(f.TRAIN_ROWS) or sum(map(len,FAMILIES.values()))!=23:
        raise ValueError('invalid folds')
    j=f.load_joint_module()
    deps=j.load_dependencies(root)
    base=f.load_json(Path('delivery87/expanded.json'))
    slots,names=f.collect_slots(raw,gold,upstream,j,deps,j.JointModel(base))
    pairs=f.build_pairs(slots,names,f.DEFAULT_GUARD_WEIGHT)
    out={}
    for topic,rows in FAMILIES.items():
        mask=~np.isin(pairs['rows'],list(rows))
        w=f.fit_pairwise_logistic(pairs['margins'][mask],pairs['diffs'][mask],pairs['weights'][mask],f.DEFAULT_L2)
        model=copy.deepcopy(base)
        model['joint']={'m88_weights':dict(zip(names,w.tolist())),'m88_bias':0.,'m88_fallback_weight':0.}
        for variant,obj in [('rule',base),('fit',model)]:
            params=j.JointModel(obj)
            counts=dict(history=0,top1=0,top5=0,local=0,false_history=0,final_tp=0,final_pred_history=0)
            for slot in slots:
                if slot['row'] not in rows:continue
                spans=sorted(slot['candidates'],key=lambda c:-(c['base_logit']+j._m88_bonus(
                    dict(zip(names,c['x'].tolist())) if c['has_m88'] else {},params)))
                if slot['historical']:
                    counts['history']+=1
                    for k in [1,5]:
                        counts['top'+str(k)]+=int(any(c['span']==slot['gold_span'] for c in spans[:k]))
                else:
                    counts['local']+=1
                    counts['false_history']+=int(bool(spans) and spans[0]['span'][0]<slot['pred'][0])
            for idx in sorted(rows):
                pred,_=j.process_dialogue(raw[idx]['turns'],upstream[idx-334]['triples'],deps,params)
                def hist(l):
                    return {(tuple(t['predicate']),t['role'],tuple(t['span'])) for t in l if t['span'][0]<t['predicate'][0]}
                counts['final_pred_history']+=len(hist(pred))
                counts['final_tp']+=len(hist(pred)&hist(gold[idx]['triples']))
            out.setdefault(variant,{})[topic]=counts
    for v in out.values():
        v['total']={k:sum(x[k] for x in v.values()) for k in counts}
        print(v['total'])
    out['upstream_sha256']=sha('tmp/devbase88.jsonl')
    out['scope']='S87 heads already trained on these rows. Only m88 head held out by topic. Rank-only uses clipped bonus before policy.'
    with Path(sys.argv[1]).open('x',encoding='utf8') as fp:json.dump(out,fp,indent=2)

if __name__=='__main__':test()
