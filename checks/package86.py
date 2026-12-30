"""Build or verify S86 offline artifacts. Exclude dependencies, logs and runtime state."""
import hashlib,json,os,sys,zipfile
from pathlib import Path,PurePosixPath
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def digest(b): return hashlib.sha256(b).hexdigest()
def write_once(p,raw):
    if p.is_file():
        if p.read_bytes()!=raw: raise ValueError('existing file differs: '+str(p))
    else:
        with p.open('xb') as stream: stream.write(raw)
def valid(name):
    p=PurePosixPath(name)
    if not p.parts or p.is_absolute() or '..' in p.parts or str(p)!=name or ':' in name or '\\' in name:
        raise ValueError('invalid path')
def file_hash(f):
    valid(f)
    if not Path(f).resolve().is_relative_to(root) or Path(f).is_symlink():raise ValueError(f)
    return digest(Path(f).read_bytes())
def verify(zfile,dest=None):
    sha=digest(zfile.read_bytes())
    if sha!=zfile.with_suffix('.sha256').read_text(encoding='ascii').split()[0]:raise ValueError('zip hash')
    with zipfile.ZipFile(zfile) as z:
        manifest='MANIFEST-S86-'+('Audit' if 'Audit' in zfile.name else 'Source')+'-SHA256.txt'
        if z.testzip() is not None: raise ValueError('crc')
        lines=z.read(manifest).decode('utf8').splitlines()
        expected={l[66:]:l[:64] for l in lines}
        if (len(lines)!=len(expected) or len(lines)+1!=len(z.namelist())
            or set(expected)|{manifest}!=set(z.namelist())):raise ValueError('file list')
        for name,h in expected.items():
            valid(name)
            if digest(z.read(name))!=h:raise ValueError(name)
        if dest:
            if not dest.resolve().is_relative_to(root/'tmp'):raise ValueError('extract below tmp')
            dest.mkdir(parents=True,exist_ok=False)
            z.extractall(dest)
            for name,h in expected.items():
                if digest((dest/name).read_bytes())!=h:raise ValueError(name)
    print(zfile.name,len(lines),zfile.stat().st_size,sha)
def build(kind,names,dest):
    output=dest/('HEART-R7-S86-'+kind+'-Offline.zip')
    hashes={f:file_hash(f) for f in sorted(names)}
    manifest=''.join(h+'  '+f+'\n' for f,h in hashes.items()).encode('utf8')
    with zipfile.ZipFile(output,'x') as z:
        for f,h in hashes.items():
            raw=Path(f).read_bytes()
            if digest(raw)!=h:raise ValueError('changed during packaging: '+f)
            z.writestr(zipfile.ZipInfo(f),raw,compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo('MANIFEST-S86-'+kind+'-SHA256.txt'),manifest)
    write_once(output.with_suffix('.sha256'),(digest(output.read_bytes())+'  '+output.name+'\n').encode('ascii'))
    verify(output)

def package(dest):
    if not dest.resolve().is_relative_to(root): raise ValueError('local output only')
    dest.mkdir(exist_ok=True)
    base='MANIFEST-S85-Source-SHA256.txt'
    old={s[66:]:s[:64] for s in Path(base).read_text(encoding='utf8').splitlines()}
    if len(old)!=2986:raise ValueError('incomplete S85')
    delta={f:{'old':h,'new':file_hash(f)} for f,h in old.items() if file_hash(f)!=h}
    write_once(Path('receipts/changes.json'),json.dumps(delta,indent=2).encode('utf8'))
    frozen=json.loads(Path('receipts/frozen.json').read_bytes())
    for f,h in frozen.items():
        if file_hash(f)!=h:raise ValueError('model drift: '+f)
    auth={f'independent86/{s[66:]}':s[:64] for s in Path('independent86/FREEZE-SHA256.txt').read_text(encoding='utf8').splitlines()}
    for f,h in auth.items():
        if file_hash(f)!=h:raise ValueError('evaluation drift: '+f)
    main=set(old)|set(frozen)|{base,'checks/package86.py','receipts/changes.json','receipts/contents86.json'}
    extra=json.loads(Path('receipts/contents86.json').read_bytes())
    for f,h in extra.items():
        if file_hash(f)!=h:raise ValueError('release drift: '+f)
    main.update(extra)
    if any('independent86/' in f or f.endswith('.log') or '/tmp/' in f for f in main):
        raise ValueError('isolated data mixed into release')
    build('Source',main,dest)
    build('Audit',set(auth)|{'independent86/FREEZE-SHA256.txt','independent86/README.md','audit85/score85.py'},dest)
if __name__=='__main__':
    if sys.argv[1]=='build':package(Path(sys.argv[2]))
    elif sys.argv[1]=='verify':verify(Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
    else:raise SystemExit('build dist or verify path.zip [tmp/newdir]')
