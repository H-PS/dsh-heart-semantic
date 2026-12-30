"""Run the registered audit in disjoint local sandboxes. Use the local Core Python."""
import os, sys, shutil, time, subprocess, json, re, tempfile, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path(__file__).resolve().parents[1]
bridge=root/'source/apps/bridge'
(root/'tmp').mkdir(exist_ok=True)
work=Path(tempfile.mkdtemp(prefix='',dir=root/'tmp'))
node=shutil.which('node')
if not node: raise SystemExit('Node required')
def environment(folder):
    folder.mkdir(exist_ok=True)
    env={k:v for k,v in os.environ.items() if k.upper() in {
        'SYSTEMROOT','WINDIR','SYSTEMDRIVE','PATHEXT','PATH','COMSPEC','NUMBER_OF_PROCESSORS','OS','PROCESSOR_ARCHITECTURE'}}
    env.update({k:str(folder) for k in 'TEMP TMP TMPDIR HOME USERPROFILE APPDATA LOCALAPPDATA'.split()})
    env.update(QQ_BRIDGE_TEST_LIVE='0',DSH_HOME=str(folder/'empty-host'),
        HEART_DATA_DIR=str(folder/'test-data'),MEMORY_CORE_DB_PATH=str(folder/'isolated.sqlite'),
        PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        POWERSHELL_TELEMETRY_OPTOUT='1')
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    return env
def call(args,folder):
    return subprocess.run([node,*args],cwd=bridge,env=environment(folder),stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=2400)
def shard(index):
    folder=work/str(index)
    p=call(['scripts/test-audit.mjs',f'--shard={index}/{count}'],folder)
    (folder/'audit.log').write_bytes(p.stdout)
    msg=p.stdout.decode('utf8','replace')
    names=tests[index-1::count]
    runs=re.findall(r'^Running ([^\s]+\.mjs)\s*$',msg,re.M)
    if names!=runs: raise ValueError(f'incomplete shard {index}, see {folder}')
    red={k:s.lower() for s,k in re.findall(r'^(FAILED|BLOCKED) ([^:\r\n]+\.mjs):',msg,re.M)}
    failed=sum(s=='failed' for s in red.values())
    blocked=len(red)-failed
    if not (red.keys()<=set(names) and f'Audit outcomes: {failed} failed; {blocked} blocked.' in msg and
            p.returncode==(1 if failed else 2 if blocked else 0)):
        raise ValueError(f'inconsistent status for shard {index}')
    return {'index':index,'scripts':len(names),'red':red,'log_sha256':hashlib.sha256(p.stdout).hexdigest()}
if __name__=='__main__':
    count=int(sys.argv[1]) if len(sys.argv)>1 else 3
    if not 1<=count<=4:raise SystemExit('use 1..4 shards')
    start=time.monotonic()
    print(work,flush=True)
    tests=json.loads(call(['scripts/test-audit.mjs','--list'],work).stdout)
    if len(set(tests))!=len(tests) or not tests: raise ValueError('invalid registration')
    with ThreadPoolExecutor(count) as pool: parts=list(pool.map(shard,range(1,count+1)))
    red={k:v for part in parts for k,v in part['red'].items()}
    report=dict(total=len(tests),passed=len(tests)-len(red),
        failed=sum(v=='failed' for v in red.values()),blocked=sum(v=='blocked' for v in red.values()),
        seconds=round(time.monotonic()-start,2),shards=parts)
    (work/'results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report),flush=True)
    sys.exit(1 if report['failed'] else 2 if report['blocked'] else 0)
