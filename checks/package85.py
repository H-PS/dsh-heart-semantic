"""Build or verify S85 offline artifacts. Exclude dependencies, logs and runtime state."""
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
        manifest='MANIFEST-S85-'+('Audit' if 'Audit' in zfile.name else 'Source')+'-SHA256.txt'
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
    output=dest/('HEART-R7-S85-'+kind+'-Offline.zip')
    hashes={f:file_hash(f) for f in sorted(names)}
    manifest=''.join(h+'  '+f+'\n' for f,h in hashes.items()).encode('utf8')
    with zipfile.ZipFile(output,'x') as z:
        for f,h in hashes.items():
            raw=Path(f).read_bytes()
            if digest(raw)!=h:raise ValueError('changed during packaging: '+f)
            z.writestr(zipfile.ZipInfo(f),raw,compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo('MANIFEST-S85-'+kind+'-SHA256.txt'),manifest)
    write_once(output.with_suffix('.sha256'),(digest(output.read_bytes())+'  '+output.name+'\n').encode('ascii'))
    verify(output)
def package(dest):
    if not dest.resolve().is_relative_to(root): raise ValueError('local output only')
    dest.mkdir(exist_ok=True)
    base='MANIFEST-S84-SHA256.txt'
    old={s[66:]:s[:64] for s in Path(base).read_text(encoding='utf8').splitlines()}
    if len(old)!=2959: raise ValueError('incomplete S84')
    added='source/apps/bridge/plugins/dsh-personality/test/memory-watch-read-authority-test.mjs'
    delta={k:{'old':h,'new':file_hash(k)} for k,h in old.items() if file_hash(k)!=h}
    if any(not k.startswith('source/apps/bridge/') for k in delta): raise ValueError('unexpected delta')
    delta[added]={'old':None,'new':file_hash(added)}
    write_once(Path('release/changes.json'),json.dumps(delta,indent=2).encode('utf8'))
    pins=json.loads(Path('release/semantic-freeze.json').read_bytes())
    for n,h in pins.items():
        if file_hash(n)!=h: raise ValueError('frozen file drift: '+n)
    main=set(old)|{base,added}|{n for n in pins if not n.startswith('audit85/')}
    main.update('checks/'+f+'.py' for f in ('bridge85','bench85','calibrate85','package85'))
    main.update('release/'+f+'.md' for f in ('api','api-review','bench','blind','calibration','plugin','plugin-review','semantic','S85交接'))
    main.update('release/'+f+'.json' for f in ('semantic-freeze','changes','challenge','diagnosis','audit','integration'))
    build('Source',main,dest)
    build('Audit',{f for f in pins if f.startswith('audit85/')},dest)
if __name__=='__main__':
    if sys.argv[1]=='build':package(Path(sys.argv[2]))
    elif sys.argv[1]=='verify':verify(Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
    else:raise SystemExit('build dist or verify path.zip [tmp/newdir]')
