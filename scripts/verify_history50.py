"""Recount recorded repair probes or reproduce them on train and synthetic text only."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest import TestCase

from scripts import test_audit_history50 as probe
from scripts.audit_history50 import ARMS, ROOT, digest, load, require
from scripts.test_audit_history50 import audit, stress, slice_utf16

EXTRA = 'f0ba526a404c77fc09446db07d1151df0a9491e13989fabdca20ef2d91f2cbe4'
PATHS = ('STRESS50-bound.json', 'AUDIT50-after.json', 'AUDIT50-recount.json')
OBJECTS = (('精装', '书'), ('印花', '衬衫'), ('小林', '画册'))


def paired(before, after, wrapped):
    """Reconcile nested output hashes against independent calls through the wrappers."""
    probe.HistoryAudit().check_report(before)
    probe.HistoryAudit().check_report(after)
    require(wrapped['synthetic_only'] and wrapped['public_calls'] == 140 and not wrapped['generated'],
            'invalid wrapper run')
    expected = {f'{n}-{dense}-{arm}' for n, dense, arm in product((20, 50), (True, False), stress.ROUTES)}
    require(set(wrapped['timings']) == expected and all(v['calls'] == len(stress.EDITS)
            for v in wrapped['timings'].values()), 'incomplete timing groups')
    require(set(wrapped['source_sha256']) == set(stress.FILES), 'missing wrapper sources')
    require(set(after['source_sha256']) == set(audit.FILES), 'missing audit sources')
    for key, value in wrapped['source_sha256'].items():
        require(after['source_sha256'][key] == value, 'different wrapper and audit versions')
    results = {name: Counter() for name in ARMS}
    for original, updated, public in zip(before['cases'], after['cases'], wrapped['cases'], strict=True):
        require(original['input'] == updated['input'] == public['input_sha256'], 'unpaired input')
        require(set(public['arms']) == set(stress.ROUTES) and all(
            original[field] == updated[field] == public[field] for field in ('length', 'dense', 'edit')),
            'unpaired scenario')
        for name, arm in (('types', 'types'), ('base', 'vote')):
            run, route = updated['arms'][name], public['arms'][arm]
            require(run['output'] == route['output_sha256'] and run['anchors'] == route['observations'],
                    'different wrapper and audit outputs')
            require(set(route) == {'output_sha256', 'observations', 'pool', 'active', 'arguments', 'events',
                                   'max_slot', 'max_turn', 'silence_events', 'votes'}
                    and all(run[k] == v for k, v in route.items() if k not in ('output_sha256', 'observations')),
                    'structure drift')
        for name, counts in results.items():
            old, new = original['arms'][name], updated['arms'][name]
            counts['same_history'] += old['history_hash'] == new['history_hash']
            for moment, row in (('before', old), ('after', new)):
                for field in ('arguments', 'events', 'history', 'cross', 'attached_eligible', 'attached_life'):
                    counts[moment + '_' + field] += row[field]
            for key, prev in old['anchors'].items():
                now = new['anchors'][key]
                counts['anchors'] += 1
                counts['before_correct'] += prev['correct']
                counts['after_correct'] += now['correct']
                counts['improved'] += now['correct'] and not prev['correct']
                counts['regressed'] += prev['correct'] and not now['correct']
                if not now['correct']:
                    counts[f"error/{updated['edit']}/{key}"] += 1
    return results


def boundary_cases():
    """Factor nominal boundaries separately from cross-speaker repetition and history density."""
    for n, dense, (prefix, noun), particle, copied in product(
            (20, 50), (False, True), OBJECTS, ('', '的'), (False, True)):
        turns, _ = stress.scenario(n, dense, 'addition')
        obj = prefix + particle + noun
        turns[-4:] = [dict(speaker='user', text=f'我买了{obj}。'),
                      dict(speaker='other', text='我买了' + (obj if copied else '苹果') + '。'),
                      dict(speaker='user', text='嗯。'),
                      dict(speaker='user', text='🫖我买了柿子；我更正一下，我买了葡萄。')]
        yield turns, obj, bool(particle), copied


def boundaries():
    observed = []
    for turns, *_ in boundary_cases():
        out, _ = stress.call(stress.analyze_dialogue, turns, config=dict(stress.BASE_CONFIG, segment_consensus=True))
        stress.checked_votes(out, True)
        stress.structure(turns, out)
        p = [len(turns)-4, 1, 2]
        event = next((e for e in out['events'] if e['predicate'] == p), {})
        life = [e['predicate'] for e in out['consumer_views']['life']['events']]
        observed.append(dict(
            input=digest(turns), output=digest(out), selected=bool(event), predicate=p,
            themes=[a['span'] for a in event.get('arguments', []) if a['role'] == 'theme'],
            offers=[(a['span'], a['confidence']) for a in out['argument_candidates']
                    if a['predicate'] == p and a['role'] == 'theme'],
            conflict=any(c['predicate'] == p and 'theme' in c['roles'] for c in out['diagnostics']['role_conflicts']),
            unresolved=event.get('unresolved'), eligible=event.get('memory_eligible'), life=p in life,
            peer_life=[p[0]+1, 1, 2] in life))
    return observed


def check_boundaries(observed):
    groups = {}
    for row, (turns, obj, marked, copied) in zip(observed, boundary_cases(), strict=True):
        p = row['predicate']
        require(row['input'] == digest(turns) and p == [len(turns)-4, 1, 2]
                and slice_utf16(turns, p) == '买', 'boundary fixture changed')
        scores = {}
        for s, score in row['offers']:
            slice_utf16(turns, s)
            require(0 <= score <= 1 and tuple(s) not in scores, 'invalid boundary offer')
            scores[tuple(s)] = score
        require(all(tuple(s) in scores for s in row['themes']), 'unoffered theme')
        target = (p[0], 3, 3 + len(obj.encode('utf-16-le')) // 2)
        require(slice_utf16(turns, target) == obj, 'boundary target changed')
        counts = groups.setdefault(f'marked={marked}/repeated={copied}', Counter())
        counts.update(calls=1, selected=row['selected'], exact=row['themes'] == [list(target)],
                      top=scores.get(target, -1) == max(scores.values(), default=-2),
                      offers=len(scores), conflicts=row['conflict'], unresolved=row['unresolved'] is True,
                      eligible=row['eligible'] is True, life=row['life'], peer_life=row['peer_life'])
    return groups


def repeated_cases():
    """Swap density. The same surface name and purchase recur under two speakers."""
    for key, turns, _ in probe.independent_cases():
        n = len(turns)
        prefix, _ = stress.scenario(n, n == 20, 'addition')
        turns[:-10] = prefix[:-10]
        turns[-3]['text'] = turns[-4]['text'] = '我买了小林的书。'
        turns[-1]['text'] = turns[-1]['text'].replace('柿子', '小林的书')
        expected = {}
        _, retract = probe.MARKERS[key.split('/')[1]]
        for name, i in (('prior', n-4), ('peer', n-3), ('old', n-1), ('new', n-1)):
            text = turns[i]['text']
            offset = text.rindex('买') if name == 'new' else text.index('买')
            start = len(text[:offset].encode('utf-16-le')) // 2
            expected[name] = ([i, start, start+1], retract and name == 'old')
        yield key, turns, expected


def repeated():
    cases = list(repeated_cases())
    results = {}
    for key, turns, expected in cases:
        result, _ = stress.call(stress.analyze_dialogue, turns, config=dict(stress.BASE_CONFIG, segment_consensus=True))
        stress.checked_votes(result, True)
        stress.structure(turns, result)
        events = {tuple(e['predicate']): e for e in result['events']}
        life = {tuple(e['predicate']) for e in result['consumer_views']['life']['events']}
        conflicts = {tuple(c['predicate']): c['roles'] for c in result['diagnostics']['role_conflicts']}
        results[key] = {}
        for name, (span, expected_retraction) in expected.items():
            e = events.get(tuple(span), {})
            results[key][name] = dict(span=span, selected=bool(e), retracted=bool(e.get('retracted')),
                                      expect=expected_retraction, revision=e.get('revision_provenance'),
                                      factuality=e.get('factuality'), life=tuple(span) in life,
                                      eligible=e.get('memory_eligible'), unresolved=e.get('unresolved'),
                                      conflicts=conflicts.get(tuple(span), []),
                                      themes=[a['span'] for a in e.get('arguments', []) if a['role'] == 'theme'])
    return dict(cases=digest(cases), calls=len(cases), generated=0, results=results)


def check_extra(doc, scenarios):
    cases = list(scenarios())
    require(doc['cases'] == digest(cases) and not doc['generated'], 'fixture changed')
    require(doc['calls'] == len(doc['results']) == len(cases) == 24, 'incomplete extra cases')
    totals = Counter()
    for key, turns, expected in cases:
        rows = doc['results'][key]
        require(rows.keys() == expected.keys(), 'missing probe')
        for name, (span, withdraw) in expected.items():
            row = rows[name]
            require(span == row['span'] and slice_utf16(turns, span) == '买'
                    and row['expect'] is withdraw, 'probe target changed')
            require((turns[span[0]]['speaker'] == 'other') == (name == 'peer'), 'speaker drift')
            if scenarios is repeated_cases and name == 'prior':
                themes = [slice_utf16(turns, s) for s in row['themes'] if s[0] == span[0]]
                totals['prior_full_theme'] += themes == ['小林的书']
                totals['prior_unresolved'] += row['unresolved'] is True
                totals['prior_theme_conflict'] += 'theme' in row['conflicts']
            if row['retracted']:
                revision = row['revision']
                cue = probe.MARKERS[key.split('/')[1]][0]
                require(revision and revision['type'] == 'correction' and revision['confirmed']
                        and revision['span'][0] == len(turns) - 1
                        and slice_utf16(turns, revision['span']) in (cue, cue.split('，')[-1]),
                        'misbound correction evidence')
            totals['anchors'] += 1
            totals['selected'] += row['selected']
            totals['expected'] += withdraw
            totals['correct_retractions'] += withdraw and row['retracted'] and row['selected']
            totals['false_retractions'] += not withdraw and row['retracted']
            totals['safe_retractions'] += bool(withdraw and row['retracted'] and row['selected']
                                               and row['factuality'] == 'not_asserted'
                                               and row['eligible'] is False and not row['life'])
            totals['missed'] += withdraw and not (row['selected'] and row['retracted'])
            totals['withdrawn_asserted'] += withdraw and row['factuality'] == 'asserted'
            totals['withdrawn_eligible'] += withdraw and row['eligible'] is True
            totals['withdrawn_life'] += withdraw and row['life']
            totals['peer_life'] += name == 'peer' and row['life']
            totals['unexpected_nonassertion'] += not withdraw and row['factuality'] != 'asserted'
            if not withdraw and name != 'peer':
                totals[name + '_life_expected'] += 1
                totals[name + '_life_missing'] += not row['life']
    return totals


def summarize(wrapped, after, extra, repeated_doc, boundary_doc):
    before = load('AUDIT50-before.json', probe.BEFORE)
    original = load('AUDIT50-extra-inherited.json', EXTRA)
    require(extra['sources'] == after['source_sha256'] and original['probe'] == extra['probe'],
            'different extra fixture or engine')
    return dict(arms=paired(before, after, wrapped),
                changed=sorted(k for k, v in after['source_sha256'].items() if before['source_sha256'][k] != v),
                inherited=check_extra(original, probe.independent_cases),
                extra=check_extra(extra, probe.independent_cases),
                repeated=check_extra(repeated_doc, repeated_cases),
                boundaries=check_boundaries(boundary_doc), boundary_sha256=digest(boundary_doc),
                wrapper_sha256=digest(wrapped), audit_sha256=digest(after),
                extra_sha256=digest(extra), repeated_sha256=digest(repeated_doc))


def record():
    src = audit.sources()
    wrapped = stress.main()
    after = audit.run()
    extra = probe.run_independent()
    more = repeated()
    boundary = boundaries()
    require(src == audit.sources() == after['source_sha256'], 'source changed')
    wrapped, after = json.loads(json.dumps([wrapped, after], allow_nan=False))
    data = dict(extra=extra, repeated=more, boundaries=boundary, calls=wrapped['public_calls'] + after['calls']
                + extra['calls'] + more['calls'] + len(boundary), generated=0,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                summary=summarize(wrapped, after, extra, more, boundary))
    for path, doc in zip(PATHS, (wrapped, after, data), strict=True):
        target = ROOT / path
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(doc, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n')
        tmp.replace(target)


def read():
    wrapped, after, data = [json.loads((ROOT / p).read_bytes()) for p in PATHS]
    require(data['script_sha256'] == sha256(Path(__file__).read_bytes()).hexdigest(), 'script drift')
    expected = summarize(wrapped, after, data['extra'], data['repeated'], data['boundaries'])
    require(data['calls'] == 296 and not data['generated'] and data['summary'] == expected, 'recount mismatch')
    return wrapped, after, data


class Verification(TestCase):
    def test_replay_and_source_binding(self):
        wrapped, after, data = read()
        for target, field in [('source_sha256', 'scripts/stress_selector49.py'), ('arm', 'output_sha256')]:
            bad = deepcopy(wrapped)
            row = bad['cases'][0]['arms']['vote'] if target == 'arm' else bad[target]
            row[field] = 'drift'
            with self.assertRaises(ValueError):
                summarize(bad, after, data['extra'], data['repeated'], data['boundaries'])

    def test_missing_and_reattributed_controls(self):
        _, _, data = read()
        for field, value in [('expect', False), ('span', [16, 1, 2]),
                             ('revision', dict(type='correction', confirmed=True, span=[19, 3, 4]))]:
            bad = deepcopy(data['extra'])
            bad['results']['20/amend']['old'][field] = value
            with self.assertRaises(ValueError):
                check_extra(bad, probe.independent_cases)
        data['repeated']['results'].pop('20/amend')
        with self.assertRaises(ValueError):
            check_extra(data['repeated'], repeated_cases)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='regenerate the three post-change reports')
    if parser.parse_args().record:
        record()
    print(json.dumps(read()[2]['summary'], indent=2, sort_keys=True))
