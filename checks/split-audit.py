"""Report counts only. Never loads raw text, private labels or held-out samples."""
from pathlib import Path
import json,sys
import numpy as np

folder=Path(sys.argv[1])
with np.load(folder/'train.npz',allow_pickle=False) as t,np.load(folder/'dev.npz',allow_pickle=False) as d:
    groups={'train':t['keys'].tolist(),**{k:d[k].tolist() for k in ('talkDev','qaDev')}}
assert all(len(x)==64 and int(x,16)>=0 for g in groups.values() for x in g)
print(json.dumps(dict(
    exact_text_only=True,
    counts={k:dict(turns=len(g),distinct=len(set(g))) for k,g in groups.items()},
    shared_unique={a+'_'+b:len(set(groups[a])&set(groups[b]))
                   for a,b in [('train','talkDev'),('train','qaDev'),('talkDev','qaDev')]}),indent=2))
