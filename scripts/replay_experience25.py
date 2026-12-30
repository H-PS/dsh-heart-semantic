"""Rebuild only the two pinned audit inputs in fresh directories and profile paired replays."""
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.recount_experience25 import BEFORE_PIN, DIR, ROOT, require

# 7b03822 contains the two restored inputs matching the earlier 786cd1b manifest.
ARMS = {
    'before': ('7b03822a2bf0e43c7a81b86e761b899b91812ce7', '24-before', BEFORE_PIN),
    'after': ('bc822d1513a8ae28aeab847a4b66b0a6cd82024e', '25-after',
              '694830c3f3109c25d92391da6519a78bbd97135ee8d4c0ad2adf4068782da791'),
}

# Runs on Linux in a clean interpreter in the directory containing only pinned files.
WORKER = """
import json, resource, sys, time
from scripts import audit_experience24 as study
pin = json.loads(sys.stdin.read())
result = study.run(pin)
from s90_lanes.integration import shadow
cases = list(study.cases())
samples = []
for _ in range(3):
    for case, row in zip(cases, result['rows'], strict=True):
        wall, cpu = time.perf_counter_ns(), time.process_time_ns()
        version, measured = study.observe(shadow, case)
        samples.append((time.process_time_ns()-cpu, time.perf_counter_ns()-wall))
        if measured != row or version != result['engine']:
            raise ValueError('prediction changed during timing')
if study.manifest() != pin:
    raise ValueError('input drift during timing')
print(json.dumps(dict(result=result, samples=samples,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
"""


def materialize(folder, name):
    commit, label, digest = ARMS[name]
    manifest = (DIR / f'EXPERIENCE{label}-pin.json').read_bytes()
    require(sha256(manifest).hexdigest() == digest, 'unrecognized manifest')
    # The two immutable manifests only name reviewed dependencies of this study.
    pin = json.loads(manifest)
    queries = ''.join(f'{commit}:{path}\n' for path in pin)
    data = subprocess.check_output(['git', 'cat-file', '--batch'], input=queries.encode(), cwd=ROOT)
    for path, checksum in pin.items():
        header, _, data = data.partition(b'\n')
        fields = header.split()
        require(len(fields) == 3 and fields[1] == b'blob', f'missing file {path}')
        size = int(fields[2])
        raw, data = data[:size], data[size+1:]
        require(sha256(raw).hexdigest() == checksum, f'wrong content {path}')
        dest = folder / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(raw)
    require(not data, 'unexpected extra files')
    return manifest


def summary(samples):
    rows = {}
    for quantity, column in zip(('cpu', 'wall'), zip(*samples, strict=True), strict=True):
        series = sorted(column)
        for p in (50, 95, 99):
            rows[f'{quantity}_p{p}_ms'] = round(series[ceil(len(series) * p / 100) - 1] / 1e6, 4)
        if quantity == 'wall':
            rows['observations_per_second'] = round(len(series) * 1e9 / sum(series), 2)
    return rows


def replay():
    require(sys.platform == 'linux', 'resource units require Linux')
    samples = {name: [] for name in ARMS}
    rss = {name: [] for name in ARMS}
    with TemporaryDirectory(prefix='experience25-') as tmp:
        base = Path(tmp)
        manifests = {name: materialize(base / name, name) for name in ARMS}
        for seed, order in ((0, ('before', 'after')), (17, ('after', 'before'))):
            for name in order:
                env = dict(os.environ, PYTHONPATH='', PYTHONHASHSEED=str(seed),
                           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
                proc = subprocess.check_output([sys.executable, '-B', '-c', WORKER], cwd=base / name,
                                               input=manifests[name], env=env)
                record = json.loads(proc)
                archived = json.loads((DIR / f'EXPERIENCE25-{name}.json').read_bytes())
                require(record['result'] == dict(archived, python=record['result']['python']),
                        'prediction drift against archive')
                rss[name].append(record['peak_rss_kib'])
                samples[name].extend(record['samples'])
    return {name: dict(commit=ARMS[name][0], count=len(samples[name]), peak_rss_kib=max(rss[name]),
                       **summary(samples[name])) for name in ARMS}


if __name__ == '__main__':
    print(json.dumps(replay(), sort_keys=True, indent=2))
