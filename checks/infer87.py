"""Research-only local offline pipeline. Verify pins and emit causal role triples."""
import argparse,json,os,sys,subprocess,tempfile
from pathlib import Path
from replay87 import pins,root
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sidecar',type=Path)
    p.add_argument('--variant',choices=['baseline','candidate'],default='candidate')
    args=p.parse_args()
    src=args.input.resolve(strict=True)
    dest=args.output.resolve()
    if dest.exists():raise FileExistsError(dest)
    side=args.sidecar.resolve() if args.sidecar else None
    if side and (args.variant=='baseline' or side.exists() or side==dest):
        raise ValueError('sidecar requires candidate and a separate new output path')
    cfg=pins()
    scratch=root/'tmp'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',QQ_BRIDGE_TEST_LIVE='0',TEMP=tmp,TMP=tmp,TMPDIR=tmp,PYTHONDONTWRITEBYTECODE='1')
        base=Path(tmp)/'base.jsonl'
        def run(*a):
            subprocess.run([sys.executable,'-B','-X','utf8',*a],check=True,stdin=subprocess.DEVNULL,cwd=root)
        if args.variant=='candidate':
            run('event87/predict.py','--input',src,'--output',base)
            run('link87/rerank.py','--input',src,'--base',base,'--model',cfg['models']['plus'],'--output',dest)
            if side:
                run('attribution87/annotate.py','--input',src,'--predictions',dest,'--output',side)
        else:
            run('strict86/predict.py','--input',src,'--output',base)
            run('causal86/rerank.py','--input',src,'--base',base,'--output',dest)
        pins()
