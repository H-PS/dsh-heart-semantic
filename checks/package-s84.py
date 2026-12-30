"""Build an allowlisted archive or verify and unpack to a fresh directory."""
from pathlib import Path, PurePosixPath
import os,hashlib,json,zipfile,sys
root=Path(__file__).resolve().parents[1]
os.chdir(root)
manifest='MANIFEST-S84-SHA256.txt'
def digest(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(Path(p).read_bytes())
def files():
    base=read('evidence/base.json')
    assert len(base)==2917
    changes={}
    for f,prior in base.items():
        assert f.startswith('source/') and not Path(f).is_symlink()
        current=digest(Path(f).read_bytes())
        if current!=prior: changes[f]={'before':prior,'after':current}
    assert len(changes)==11
    delta=Path('evidence/changes.json')
    if delta.exists(): assert changes==read(delta)
    else: delta.write_text(json.dumps(changes,indent=2),encoding='utf8')
    frozen=read('semantic/freeze.json')
    for f,h in frozen.items(): assert digest(Path('semantic',f).read_bytes())==h
    items=list(base)+['semantic/freeze.json']+['semantic/'+f for f in frozen]
    items+=['checks/'+n for n in (
        'bridge-cross.mjs','cms.locator.mjs','cms.probe.mjs','cms.quote-protection.mjs',
        'core-perf.relation_cursor.py','core.relation_window.py','pco.boundary-negation.mjs',
        'package-s84.py','verify-s84.py','split-audit.py','replay-dev.py')]
    items+=['evidence/'+n+'.json' for n in ('base','bridge-base','node-deps','retry','splits','verified-checks','replay-dev','changes','integration')]
    items+=['evidence/'+n+'.md' for n in ('bridge-base','bridge-cross','cms-review','core-perf','core-red','semantic-review','identity','cms','core','pco')]
    items+=['handoff/收口报告.md']
    return sorted(items)
def build(target):
    names=files()
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        lines=[]
        for name in names:
            b=Path(name).read_bytes()
            z.writestr(zipfile.ZipInfo(name),b,compress_type=zipfile.ZIP_DEFLATED)
            lines.append(digest(b)+'  '+name+'\n')
        z.writestr(zipfile.ZipInfo(manifest),''.join(lines).encode('utf8'),compress_type=zipfile.ZIP_DEFLATED)
    with target.with_suffix('.sha256').open('x',encoding='ascii') as fp:
        fp.write(digest(target.read_bytes())+'  '+target.name+'\n')
def verify(target,out=None):
    checksum=digest(target.read_bytes())
    assert target.with_suffix('.sha256').read_text(encoding='ascii').split()[0]==checksum
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        lines=z.read(manifest).decode('utf8').splitlines()
        names={line[66:]:line[:64] for line in lines}
        assert len(lines)==len(names)==len(z.namelist())-1
        assert set(z.namelist())==set(names)|{manifest}
        for name,h in names.items():
            assert name==str(PurePosixPath(name)) and not name.startswith('/') and '..' not in PurePosixPath(name).parts
            assert ':' not in name and chr(92) not in name
            assert digest(z.read(name))==h,name
        if out:
            out.mkdir(parents=True,exist_ok=False)
            z.extractall(out)
            for name,h in names.items(): assert digest((out/name).read_bytes())==h
    print(json.dumps(dict(entries=len(lines),sha256=checksum,bytes=target.stat().st_size,crc='ok')))
if __name__=='__main__':
    if not __debug__: raise SystemExit('Do not disable assertions')
    target=Path(sys.argv[2]).resolve()
    if not target.is_relative_to(root):raise SystemExit('local bundle only')
    if sys.argv[1]=='build': build(target)
    elif sys.argv[1]!='verify':raise SystemExit('expected build or verify')
    dest=None
    if len(sys.argv)==4:
        dest=Path(sys.argv[3]).resolve()
        assert dest.is_relative_to(root/'tmp')
    verify(target,dest)
