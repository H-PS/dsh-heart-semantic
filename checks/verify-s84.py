"""Run with the local Core venv. No network downloads or host configuration."""
from pathlib import Path
import os, subprocess, sys, tempfile, json, re, hashlib, shutil
root = Path(__file__).resolve().parents[1]
bridge = root/'source/apps/bridge'
core = root/'source/apps/memory-core'
tmp = root/'tmp'
tmp.mkdir(exist_ok=True)
sandbox = Path(tempfile.mkdtemp(dir=tmp,prefix='offline-'))
env = {k: v for k,v in os.environ.items() if k.upper() in (
    'SYSTEMROOT','WINDIR','COMSPEC','PATH','PATHEXT','PROCESSOR_ARCHITECTURE','NUMBER_OF_PROCESSORS','SYSTEMDRIVE','OS')}
for key in 'TEMP TMP TMPDIR HOME USERPROFILE LOCALAPPDATA APPDATA'.split():
    env[key]=str(sandbox)
env.update(DSH_HOME=str(sandbox/'host'),HEART_DATA_DIR=str(sandbox/'data'),
           MEMORY_CORE_DB_PATH=str(sandbox/'test.sqlite'),
           MEMORY_CORE_SCHEMA=str(core/'sql/authoritative/_v12_schema.sql'),
           PYTHONPATH=str(core/'src'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
           QQ_BRIDGE_TEST_LIVE='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
results=[]
def run(name,cmd,cwd=root):
    p=subprocess.run(cmd,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,timeout=600)
    msg=p.stdout.decode('utf8','replace')
    (sandbox/(str(len(results))+'.log')).write_bytes(p.stdout)
    info={'name':name,'exit':p.returncode}
    counts=re.findall(r'(?:^|\n)(?:ℹ |# )pass (\d+)',msg)
    if counts: info['passed']=int(counts[-1])
    if name=='core-full': info['summary']=msg.strip().splitlines()[-1]
    results.append(info)
    print(info,flush=True)
    if p.returncode: print(msg[-800:],flush=True)
node=shutil.which('node')
if not node: raise SystemExit('Node.js required')
base=json.loads((root/'evidence/base.json').read_bytes())
for file in base:
    if file.endswith('.mjs') and hashlib.sha256((root/file).read_bytes()).hexdigest()!=base[file]:
        run('syntax '+Path(file).name,[node,'--check',file])
for test in ('cms.quote-protection','pco.boundary-negation','bridge-cross'):
    run(test,[node,'checks/'+test+'.mjs'])
for name in ('audit-registration','r7-context','r7-admission','r7-delivery','r7-resume',
             'r7-weak-original-quote','r7-memory-scoped-ingress','r7-material-consumer-invariant','heart-cms-projection'):
    run(name,[node,'scripts/test-'+name+'.mjs'],bridge)
run('cms-stress',[node,'--test',*['scripts/stress-lab/r7-cms-'+s+'.mjs' for s in (
    'short-confirm.fixture.test','short-confirm-budget.fixture.test','preflight-witness.fixture')]],bridge)
for file in ('core.relation_window.py','core-perf.relation_cursor.py'):
    run(file,[sys.executable,'-B','checks/'+file])
if '--full-core' in sys.argv:
    run('core-full',[sys.executable,'-B','-m','pytest','-p','no:cacheprovider','--basetemp',str(sandbox/'tests'),'-q','--tb=short'],core)
(sandbox/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print(sandbox)
raise SystemExit(int(any(r['exit'] for r in results)))
