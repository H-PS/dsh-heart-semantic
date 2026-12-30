"""Audit the installed segment switch through the public API on dev and synthetic loads."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import utf16_length, validate_result
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from scripts import recount_selector45 as scorer, recount_selector46 as audit
from scripts.recount_selector45 import ROOT, digest

REFERENCE = ROOT / 'SELECT46-AUDIT.json'
REFERENCE_SHA = '1d396e04660a3477daf58bd03954f0543d14103fd6e18530637e143424b8ec19'
POLICY = 'rank:segment-ta-v1'
TARGET = 'ac97faa7c615376fdc1015989e499e1f94e3669880e316c4f648d8c490dcd60b'
AUX = '0782bb6e95c590a7f071945b20ec5223d70521937c01920eb427d32b6c00e9ee'
BASE_CONFIG = dict(mode='candidate', state_subjects=True, subject_types=True)
VERSIONS = ('s90-engine/1.12.0', 's90-engine/1.13.0')
STAGES = dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
REPEATS = 21

# One original 50-turn conversation and its first 20 turns. No model selection.
LINES = (
    '🍵我在旧书店买了两本画册。', '画的是什么？',
    '一本讲海鸟，另一本是灯塔。', '你带到工作室了吗？',
    '我没带画册。', '那我们先聊海报吧。',
    '小林说：“我改了标题。”', '颜色也换了？',
    '如果周六下雨，我就改海报的底色。', '还是纸质版吗？',
    '嗯。', '我借你一把裁纸刀吧。',
    '好呀，明天放门卫就成。', '想起来了，楼下刚贴了通知。',
    '什么通知？', '明天停电。',
    '那我明天带相机过去。', '你确定吗？',
    '不对，刚才那句收回。', '好，等你再决定。',
    '说回那两本书，你想看哪一本？', '海鸟那本吧。',
    '我昨晚把它借给小周了。', '没事，灯塔也行。',
    '灯塔那本还在家里。', '对了，窗边的薄荷怎么样了？',
    '快干了，叶子有点卷。', '你昨晚不是浇过水吗？',
    '我没有浇水。', '哦，那是我记岔了。',
    '刚才下楼碰到小林。', '她还在做海报吗？',
    '她说：“我已经交稿了。”', '这么快！',
    '你要的裁纸刀我找到了。', '我记得你那把钝了。',
    '是另一把，去年买的。', '那你先收好。',
    '如果你今晚有空，我就送过去。', '晚上我不在家。',
    '好。', '附近的展览今天开幕了。',
    '我周末想带妈妈去看。', '听说门票很难订。',
    '我还没订票。', '别急，晚点再看看。',
    '🖼️说回灯塔，我终于翻到最后一页了。', '有海上的日落吗？',
    '有啊，还夹着一张旧车票。', '下次一起看吧。',
)
# Sparse checks only. They deliberately do not assign truth values to other predicates.
PROBES = ((4, '带', 'negated'), (6, '改', 'quoted'), (8, '改', 'hypothetical'),
          (28, '浇', 'negated'), (32, '交稿', 'quoted'), (38, '送', 'hypothetical'),
          (44, '订', 'negated'))


def trajectory(length):
    return [dict(speaker='甲乙'[i % 2], text=text) for i, text in enumerate(LINES[:length])]


def probe(turns, result):
    candidates = {tuple(c['predicate']) for c in result['candidates']}
    events = {tuple(e['predicate']): e for e in result['events']}
    records = []
    for t, word, flag in PROBES:
        if t >= len(turns):
            continue
        text = turns[t]['text']
        if text.count(word) != 1:
            raise ValueError('ambiguous stress anchor')
        start = utf16_length(text[:text.index(word)])
        key = (t, start, start + utf16_length(word))
        event = events.get(key, {})
        records.append(dict(anchor=key, expected=flag, offered=key in candidates, selected=bool(event),
                            recognized=event.get(flag) is True, factuality=event.get('factuality'),
                            eligible=event.get('memory_eligible')))
    return records


def checked_votes(result, enabled):
    """Do not trust a successful status without checking the public evidence."""
    diag = result['diagnostics']
    if (result['engine_version'] != VERSIONS[bool(enabled)] or diag['segment_decoder'] != 'rank:segment-empty'
            or diag['stages'] != STAGES or diag['selected'] != 'candidate' or diag['route_mode'] != 'candidate'
            or diag['errors'] or diag['missing_modules'] or diag['input_mutations']
            or any(diag[field]['status'] != 'RUN' for field in ('state_subjects', 'subject_types'))
            or diag['role_decoder'] != 'rank:role-v3' or 'bio_guard' in diag):
        raise ValueError('degraded or divergent route')
    counts = Counter(promoted=0, demoted=0)
    for candidate in result['candidates']:
        tags = candidate['evidence']
        markers = [tag for tag in tags if isinstance(tag, str) and tag.startswith(POLICY + ':')]
        if not markers:
            continue
        if enabled and markers == [POLICY + ':add'] and audit.ALT not in tags:
            counts['promoted'] += 1
        elif enabled and markers == [POLICY + ':drop'] and tags.count(audit.ALT) == 1:
            counts['demoted'] += 1
        else:
            raise ValueError('vote markers disagree with selected path')
    info = diag.get('segment_consensus')
    if enabled:
        expected = dict(policy=POLICY, target_sha256=TARGET, auxiliary_sha256=AUX, status='RUN', **counts)
        if digest(info) != digest(expected):
            raise ValueError('unverified vote diagnostics')
    elif 'segment_consensus' in diag:
        raise ValueError('unexpected intervention')
    return counts


def compare_votes(original, revised):
    """Verify membership changes independently, with per-turn bounds and overlap checks."""
    counts = Counter(promoted=0, demoted=0)
    widths, active = Counter(), Counter()
    for old, new in zip(original, revised, strict=True):
        if old['predicate'] != new['predicate'] or old['kind'] != new['kind']:
            raise ValueError('candidate geometry changed')
        t, start, end = new['predicate']
        widths[t] += 1
        before, after = old['evidence'], new['evidence']
        if (audit.ALT in before) == (audit.ALT in after):
            expected = before
        elif audit.ALT in before:
            expected = [tag for tag in before if tag != audit.ALT] + [POLICY + ':add']
            counts['promoted'] += 1
        else:
            expected = [*before, audit.ALT, POLICY + ':drop']
            counts['demoted'] += 1
        if expected != after:
            raise ValueError('marker transition mismatch')
        if audit.ALT not in after:
            if active[t] > start:
                raise ValueError('overlapping active candidates')
            active[t] = end
    if len(revised) > 192 or max(widths.values(), default=0) > 8:
        raise ValueError('candidate budget exceeded')
    return counts


def decode(turns, enabled):
    config = BASE_CONFIG.copy()
    if enabled is not None:
        config['segment_consensus'] = enabled
    supplied = deepcopy(turns)
    cpu, wall = process_time_ns(), perf_counter_ns()
    result = analyze_dialogue(supplied, config)
    elapsed = process_time_ns() - cpu, perf_counter_ns() - wall
    if supplied != turns:
        raise ValueError('input changed')
    validate_result(result, turns)
    votes = checked_votes(result, enabled)
    result.pop('elapsed_ms')
    return result, votes, elapsed


def distribution(samples):
    def percentiles(series):
        ordered = sorted(series)
        return {'p' + str(q): round(ordered[ceil(q * len(series) / 100) - 1] / 1e6, 4)
                for q in (50, 95, 99)}

    cpu, wall = zip(*samples)
    return dict(calls=len(samples), cpu_ms=percentiles(cpu), wall_ms=percentiles(wall),
                calls_per_wall_second=round(1e9 * len(samples) / sum(wall), 3))


def stored_summary(rows, outputs, base, reference):
    # SELECT45 requires the same engine string on both sides. The route has already
    # checked both distinct versions. Omit this metadata in temporary scoring views.
    def structural(items):
        return {key: {k: out[k] for k in ('events', 'candidates', 'triples', 'argument_candidates')} |
                dict(engine_version=None) for key, out in items.items()}

    current, control = structural(outputs), structural(base)
    summary = scorer.recount(rows, current, control)
    summary.update(audit.breakdown(rows, current, control))
    summary['signature'] = audit.signature(outputs[row['id']] for row in rows)
    # The public route does not expose internal path counts or per-clause abstentions.
    expected = {k: v for k, v in reference.items() if k != 'operations'}
    if digest(summary) != digest(expected):
        failed = sorted(k for k in summary.keys() | expected.keys() if digest(summary.get(k)) != digest(expected.get(k)))
        raise ValueError('SELECT46 result drift: ' + ', '.join(failed))
    return summary


def dev(rows, reference):
    base, voted = {}, {}
    changes, status = Counter(), {}
    samples = {name: [] for name in audit.ARMS}
    # Warm both configurations before timing. Time only the public calls.
    for enabled in (None, True):
        decode(rows[0]['turns'], enabled)
    for row in rows:
        key, turns = row['id'], row['turns']
        prior, _, first = decode(turns, None)
        updated, votes, second = decode(turns, True)
        restored, _, _ = decode(turns, False)
        samples['base'].append(first)
        samples['ta_drop_add'].append(second)
        if digest(prior) != digest(restored):
            raise ValueError('switch-off did not reproduce entire baseline')
        if votes != compare_votes(prior['candidates'], updated['candidates']):
            raise ValueError('votes differ from observed changes')
        changes.update(votes)
        base[key], voted[key] = prior, updated
    operations = reference['ta_drop_add']['operations']
    if any(operations[field] != count for field, count in changes.items()):
        raise ValueError('observed vote total changed')
    records = {}
    for name, outputs in zip(audit.ARMS, (base, voted)):
        records[name] = stored_summary(rows, outputs, base, reference[name])
        status[name] = Counter()
        for row in rows:
            truth = {tuple(e['predicate']) for e in row['gold']['events']}
            for event in outputs[row['id']]['events']:
                if tuple(event['predicate']) in truth and event['status'] != event['factuality']:
                    status[name][f"{event['factuality']} -> {event['status']}"] += 1
        if sum(status[name].values()) != records[name]['risk']['status_disagrees']:
            raise ValueError('missing status discrepancy')
    return dict(arms=records, calls=3 * len(rows) + 2, warmup=2,
                warm={name: distribution(pairs) for name, pairs in samples.items()}, off_identical=len(rows), vote_changes=changes,
                engine=dict(zip(audit.ARMS, VERSIONS)), status_disagreements=status)


def load_test(length, enabled):
    turns = trajectory(length)
    initial, votes, cold = decode(turns, enabled)
    samples = []
    fingerprint = digest(initial)
    for _ in range(REPEATS):
        result, _, elapsed = decode(turns, enabled)
        if digest(result) != fingerprint:
            raise ValueError('non-deterministic trajectory')
        samples.append(elapsed)
    # Linux VmHWM reflects this executable, excluding parent peak before exec.
    peak = next(int(line.split()[1]) for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith('VmHWM:'))
    counts = Counter(c['predicate'][0] for c in initial['candidates'])
    return dict(input_sha256=digest(turns), output_sha256=fingerprint, probes=probe(turns, initial),
                candidates=[{key: c[key] for key in ('predicate', 'kind', 'evidence')} for c in initial['candidates']],
                cold_cpu_ms=round(cold[0] / 1e6, 4), cold_wall_ms=round(cold[1] / 1e6, 4),
                warm=distribution(samples), process_peak_kib=peak, predicate_count=sum(counts.values()),
                predicate_turn_max=max(counts.values()), arguments=len(initial['argument_candidates']),
                events=len(initial['events']), votes=votes, engine=initial['engine_version'])


def benchmark(length):
    arms = {}
    for arm in (audit.ARMS if length == 20 else reversed(audit.ARMS)):
        output = subprocess.check_output([sys.executable, '-B', '-m', 'scripts.audit_consensus48',
                                         '--worker', arm, '--length', str(length)],
                                        cwd=ROOT.parents[2], env=dict(os.environ, PYTHONHASHSEED='0',
                                        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        arms[arm] = json.loads(output)
    before, after = (arms[name] for name in audit.ARMS)
    if (before['input_sha256'] != after['input_sha256']
            or compare_votes(before.pop('candidates'), after.pop('candidates')) != after['votes']):
        raise ValueError('load comparison mismatch')
    return arms


def main():
    data = REFERENCE.read_bytes()
    if sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError('changed reference audit')
    reference = json.loads(data)
    rows = read_rows('dev')
    if digest(rows) != scorer.DEV or digest(rows) != reference['dev_sha256']:
        raise ValueError('changed dev data')
    replay = dev(rows, reference['dev']['arms'])
    loads = {length: benchmark(length) for length in (20, 50)}
    return dict(reference_sha256=REFERENCE_SHA, dev_sha256=scorer.DEV, config=BASE_CONFIG,
                auxiliary_sha256=AUX, target_sha256=TARGET, development_only=True, dev=replay, loads=loads,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                source_sha256={path: sha256((ROOT.parents[2] / 's90_lanes' / path).read_bytes()).hexdigest()
                               for path in ('predicate/api.py', 'predicate/consensus.py', 'integration/api.py')},
                python=platform.python_version(), platform=platform.system(), architecture=platform.machine(),
                public_calls=replay['calls'] + 4 * (REPEATS + 1), fallback_calls=0, generated=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--worker', choices=audit.ARMS, help=argparse.SUPPRESS)
    parser.add_argument('--length', type=int, choices=(20, 50), help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts.worker and opts.length:
        print(json.dumps(load_test(opts.length, opts.worker != 'base'), allow_nan=False))
    elif opts.worker or opts.length:
        parser.error('worker and length must be given together')
    elif opts.save:
        scorer.save(main(), ROOT / 'SELECT48-AUDIT.json')
    else:
        print(json.dumps(main(), sort_keys=True, indent=2, allow_nan=False))
