"""Training-only export from approved indices. No evaluation directory dependency."""
from pathlib import Path
import os,sys,json,hashlib
root=Path(__file__).resolve().parents[1]
os.chdir(root)
target=Path(sys.argv[1]).resolve()
if not target.is_relative_to(root/'tmp'): raise ValueError('choose a fresh tmp directory')
target.mkdir(parents=True,exist_ok=False)
pin=json.loads(Path('delivery87/split.json').read_bytes())
for k in ('input','gold'):
    prefix=root.parent/'HEART-R7-S86-Local/rank86/dev'/('train.'+k+'.jsonl')
    old=prefix.read_bytes().splitlines()
    new=Path('approved87',k+'.jsonl').read_bytes().splitlines()
    if len(old)!=334: raise ValueError('unexpected original training count')
    data=[*old,*new]
    raw=''.join(json.dumps(json.loads(l),ensure_ascii=False,separators=(',',':'))+'\n' for l in data).encode()
    if hashlib.sha256(raw).hexdigest()!=pin['digests'][k+'.jsonl']:raise ValueError('data drift')
    (target/(k+'.jsonl')).write_bytes(raw)
print(len(data),'training dialogues verified')
