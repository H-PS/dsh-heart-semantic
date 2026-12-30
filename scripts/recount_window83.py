"""Check WINDOW83's archived observations, independently of the scorer and predictors."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re


DIR = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
ARCHIVE = DIR / 'WINDOW83-AUDIT.json'
PROTOCOL = DIR / 'WINDOW83-AUDIT.md'
PROTOCOL_SHA = 'e705dc1ce6d32d72d4910ab6cd4db34dd03dfe7a4aed2eeeca5cf793416e335e'
MANIFEST_SHA = '9185b9b3b75e08ca0a6c42f9f06712ca071fc09ad28991bde54585a80a58be83'
MAIN = (20, 50, 51, 112)
EDGES = (19, 20, 50, 51, 52, 65, 66, 67, 83, 100, 101, 112)
LENGTHS = sorted(set(EDGES) | {size - 1 for size in EDGES})
ARMS = ('W', 'C', 'T')
CAP = 192
PARTITIONS = (('age_0', 'age_1_19', 'age_20_49'), ('plain_prefix', 'after_astral'),
              ('subject_out', 'other_explicit'))
QUALITY = set('''sections probes hits ceiling feasible_sections feasible_hits feasible_probes candidates
                 duplicates outside unique_retained positive_turns starved_positive silent_turns
                 silent_with_candidates tail_starved tail_any tail_last'''.split())
DRIFT = set('''edges active rewritten vanished silent_both_positive added removed common
               attributes_changed previous_hits lost'''.split())


def require(condition, where):
    if not condition:
        raise ValueError(where)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def counts(row, keys, where):
    require(row.keys() == keys and all(type(value) is int and value >= 0 for value in row.values()), where)


def capacity(probes):
    ceiling = min(probes, CAP)
    return ceiling, int(10 * ceiling >= 9 * probes)


def check_quality(row, size, probes, arm, where):
    buckets = set().union(*PARTITIONS)
    if size == 20:
        buckets.remove('age_20_49')
    if size <= 50:
        buckets.remove('subject_out')
    counts(row, QUALITY | {key + suffix for key in buckets for suffix in ('_hits', '_probes')}, where)
    hits = row['hits']
    ceiling, feasible = capacity(probes)
    require(row['sections'] == 1 and row['probes'] == probes and row['ceiling'] == ceiling and
            row['feasible_sections'] == feasible and row['feasible_hits'] == feasible * hits and
            row['feasible_probes'] == feasible * probes, where + ' feasibility')
    for partition in PARTITIONS:
        for suffix in ('hits', 'probes'):
            require(sum(row.get(key + '_' + suffix, 0) for key in partition) == row[suffix],
                    where + ' partition ' + suffix)
    require(all(row[key + '_hits'] <= row[key + '_probes'] for key in buckets), where + ' bucket')
    retained = row['unique_retained']
    outside = row['outside']
    unique_outside = row['candidates'] - row['duplicates'] - retained
    require(0 <= unique_outside <= outside and bool(unique_outside) == bool(outside) and
            (not outside or (arm == 'C' and size > 50)) and hits <= retained and
            (arm != 'W' or row['candidates'] <= CAP), where + ' candidates')
    positive = row['positive_turns']
    require(positive + row['silent_turns'] + int(size == 112) == min(size, 50) and
            row['silent_with_candidates'] <= row['silent_turns'] and 1 <= positive <= probes and
            row['tail_starved'] <= row['starved_positive'] <= min(positive, probes - hits), where + ' turns')
    require(row['age_0_probes'] > 0 and row['tail_any'] == int(row['age_0_hits'] > 0) and
            int(row['age_0_hits'] == row['age_0_probes']) <= row['tail_last'] <= row['tail_any'] and
            row['tail_any'] + row['tail_starved'] <= 1, where + ' tail')


def check_edge(change, size, before, after, where):
    counts(change, DRIFT, where)
    active, rewritten = change['active'], change['rewritten']
    common, added, removed = change['common'], change['added'], change['removed']
    kept_hits = change['previous_hits'] - change['lost']
    require(change['edges'] == 1 and active + change['silent_both_positive'] <= min(49, size - 1) and
            change['vanished'] <= min(rewritten, removed) and rewritten <= min(active, added + removed) and
            bool(rewritten) == bool(added + removed) and active - rewritten <= common and
            change['attributes_changed'] <= common and 0 <= kept_hits <= common and change['lost'] <= removed,
            where + ' drift')
    if before['geometry_sha256'] == after['geometry_sha256']:
        require(not rewritten, where + ' unchanged geometry')
    if 'quality' in before:
        previous = before['quality']
        slid_out = previous['unique_retained'] - common - removed
        require(0 <= previous['hits'] - change['previous_hits'] <= slid_out, where + ' slide')
    if 'quality' in after:
        current = after['quality']
        tail = current['unique_retained'] - common - added
        gained = current['hits'] - current['age_0_hits'] - kept_hits
        require(0 <= gained <= added and tail >= current['age_0_hits'] and
                current['tail_starved'] == int(tail == 0), where + ' overlap')
        occupied = current['positive_turns'] - current['starved_positive'] + current['silent_with_candidates']
        require(0 <= active - change['vanished'] + bool(tail) - occupied <= int(size == 112),
                where + ' occupied')


def check_measurements(arm, group, stories):
    checks, failures = group['checks'], group['hard_failures']
    expected = {'calls'}
    calls = 1 + stories * (3 * len(MAIN) + 2 * (len(LENGTHS) - len(MAIN)))
    if arm == 'W':
        expected.update(('prefix_tests', 'prefix_span_delta', 'clipped_different', 'clipped_span_delta'))
        calls += 2 * stories
    counts(checks, expected, arm + ' checks')
    require(checks['calls'] == calls and all(type(value) is int and 0 < value <= calls
                                            for value in failures.values()), arm + ' calls/failures')
    if arm == 'W':
        require(checks['prefix_tests'] == stories, 'W prefix_tests')
        for kind, changed in [('prefix', failures.get('prefix_sensitive', 0)),
                              ('clipped', checks['clipped_different'])]:
            require(changed <= stories and changed <= checks[kind + '_span_delta'] <= 2 * CAP * changed,
                    'W ' + kind + ' delta')
    require(type(group['peak_rss_kib']) is int and group['peak_rss_kib'] > 0, arm + ' RSS')
    require(set(group['timing']) == set(map(str, MAIN)), arm + ' timing sizes')
    for size, timing in group['timing'].items():
        where = arm + '/' + size + ' timing'
        require(type(timing['n']) is int and timing['n'] == 3 * stories, where)
        for metric in ('wall_ms', 'cpu_ms'):
            ranks = [timing[metric][key] for key in ('p50', 'p95', 'p99')]
            require(all(type(value) in (float, int) and isfinite(value) and value > 0 for value in ranks)
                    and ranks == sorted(ranks), where + ' ' + metric)


def recount_arm(arm, group, samples):
    observations = group['observations']
    require(group['arm'] == arm and observations.keys() == samples.keys(), arm + ' stories')
    check_measurements(arm, group, len(samples))
    by_size, by_load, by_edge = (defaultdict(Counter) for _ in range(3))
    totals, drift = Counter(), Counter()
    for name, sample in samples.items():
        rows = observations[name]
        require(set(rows) == set(map(str, LENGTHS)), arm + '/' + name + ' lengths')
        for size in LENGTHS:
            key = str(size)
            where = f'{arm}/{name}/{size}'
            row = rows[key]
            fields = {'geometry_sha256'}
            if size in MAIN:
                fields.add('quality')
            if size in EDGES:
                fields.add('drift')
            require(row.keys() == fields and re.fullmatch('[0-9a-f]{64}', row['geometry_sha256']), where)
            if size in MAIN:
                quality = row['quality']
                check_quality(quality, size, sample['probes'][MAIN.index(size)], arm, where)
                totals.update(quality)
                by_size[key].update(quality)
                by_load[sample['load']].update(quality)
            if size in EDGES:
                check_edge(row['drift'], size, rows[str(size - 1)], row, where)
                drift.update(row['drift'])
                by_edge[key].update(row['drift'])
    rebuilt = dict(totals=totals, by_size=by_size, by_load=by_load, drift=drift, by_edge=by_edge)
    for key, values in rebuilt.items():
        require(canonical(values) == canonical(group[key]), arm + ' ' + key)
    return dict(**rebuilt, hard_failures=group['hard_failures'], checks=group['checks'],
                p95={key: timing['wall_ms']['p95'] for key, timing in group['timing'].items()},
                peak_rss_kib=group['peak_rss_kib'])


def check_controls(arms, samples):
    for name in samples:
        window, full, trimmed = (arms[arm]['observations'][name] for arm in ARMS)
        for size in map(str, LENGTHS):
            if int(size) <= 50:
                require(full[size] == trimmed[size], f'C/T {name}/{size} same input')
            if 'quality' in window[size]:
                reference = window[size]['quality']
                for key, value in reference.items():
                    if key.endswith('_probes') or key in ('positive_turns', 'silent_turns'):
                        require(full[size]['quality'][key] == trimmed[size]['quality'][key] == value,
                                f'{name}/{size} shared {key}')


def rate(row, numerator='hits', denominator='probes'):
    require(row[denominator] > 0, 'empty denominator: ' + denominator)
    return Fraction(row[numerator], row[denominator])


def decide(arms):
    window, full, trimmed = (arms[arm] for arm in ARMS)
    totals, drift = window['totals'], window['drift']
    silent = Counter(window['by_edge']['19'])
    silent.update(window['by_edge']['52'])
    rewrite = rate(drift, 'rewritten', 'active')
    pooled_delta = rate(totals) - rate(trimmed['totals'])
    load_delta = {load: rate(group) - rate(trimmed['by_load'][load]) for load, group in window['by_load'].items()}

    def wall_ratio(size, baseline):
        return Fraction(str(window['p95'][size])) / Fraction(str(baseline['p95'][size]))

    ratios = {'20/C': wall_ratio('20', full), '50/C': wall_ratio('50', full),
              '112/C': wall_ratio('112', full), '112/T': wall_ratio('112', trimmed)}
    gates = dict(
        valid=not any(group['hard_failures'] for group in arms.values()),
        feasible=rate(totals, 'feasible_hits', 'feasible_probes') >= Fraction(9, 10),
        last=rate(totals, 'tail_last', 'sections') >= Fraction(9, 10),
        starvation=totals['tail_starved'] == 0,
        pooled=pooled_delta >= Fraction(-2, 100),
        per_load=min(load_delta.values()) >= Fraction(-5, 100),
        rewrite=rewrite <= Fraction(5, 100),
        relative_rewrite=rewrite - rate(trimmed['drift'], 'rewritten', 'active') <= Fraction(2, 100),
        loss=rate(drift, 'lost', 'previous_hits') <= Fraction(5, 100),
        silent_loss=rate(silent, 'lost', 'previous_hits') <= Fraction(1, 100),
        early_wall=max(ratios['20/C'], ratios['50/C']) <= Fraction(5, 4),
        late_wall=ratios['112/C'] <= Fraction(4, 5) and ratios['112/T'] <= Fraction(5, 4),
        memory=4 * window['peak_rss_kib'] <= 5 * full['peak_rss_kib'])
    return dict(gates=gates, pass_all=all(gates.values()), failed=[key for key in gates if not gates[key]],
                silent_loss=[silent['lost'], silent['previous_hits']], pooled_pp=float(100 * pooled_delta),
                by_load_pp={key: float(100 * delta) for key, delta in load_delta.items()},
                wall_ratios={key: float(ratio) for key, ratio in ratios.items()})


def verify(record):
    require(sha256(canonical(record['manifest'])).hexdigest() == MANIFEST_SHA, 'manifest')
    require(set(record['arms']) == set(ARMS) and type(record['generative_calls']) is int
            and record['generative_calls'] == 0, 'arms or generative calls')
    samples = record['manifest']['samples']
    arms = {arm: recount_arm(arm, record['arms'][arm], samples) for arm in ARMS}
    check_controls(record['arms'], samples)
    result = decide(arms)
    require(canonical(result['gates']) == canonical(record['gates']), 'gates')
    require(result['pass_all'] is record['pass_all'], 'pass_all')
    return dict(consistent=True, **result, arms=arms)


if __name__ == '__main__':
    try:
        require(sha256(PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_SHA, 'preregistration')
        raw = ARCHIVE.read_bytes()
        review = verify(json.loads(raw))
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise SystemExit(f'WINDOW83 contradiction: {error}') from error
    for measurements in review['arms'].values():
        for breakdown in ('by_edge', 'by_load', 'by_size'):
            del measurements[breakdown]
    print(json.dumps(dict(archive_sha256=sha256(raw).hexdigest(), **review), sort_keys=True, indent=2))
