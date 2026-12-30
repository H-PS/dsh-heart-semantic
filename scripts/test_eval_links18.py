"""Independent, aggregate-only checks for the informal LINKS18 freeze."""
import ast
from collections import Counter
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import eval_links18 as ev
else:
    import eval_links18 as ev

from s90_integrated import decoder
from s90_lanes.argument import link


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/s90-final/v3'
MANIFEST = REPORTS / 'LINKS18-freeze.json'
REFERENCE = REPORTS / 'SLOTS16-baseline.json'
CURRENT = ROOT / 's90_lanes/role_rank.json'
SCRIPT = ROOT / 'scripts/eval_links18.py'
PIN = 'c77f16a13ef042938c1e0b907a9a40306627b8d2aa52d8b875f9af1cabcb5ff8'
STAGES = ('predicate', 'argument', 'crossturn', 'joint')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def independently_read():
    """Parse the literal using delimiters and encoded byte lengths, without ev.parse."""
    raw = MANIFEST.read_bytes()
    require(sha256(raw).hexdigest() == PIN, 'manifest drift')
    frozen = json.loads(raw)
    source = SCRIPT.read_bytes()
    literal, = [ast.literal_eval(node.value) for node in ast.parse(source).body
                if isinstance(node, ast.Assign) and
                any(getattr(t, 'id', None) == '_PROBES' for t in node.targets)]
    for name, data in [('evaluator', source), ('baseline', REFERENCE.read_bytes()),
                       ('corpus', literal.encode('utf8'))]:
        require(sha256(data).hexdigest() == frozen[name + '_sha256'], name + ' drift')
    rows = []
    for line in literal.strip().splitlines():
        group, _, dialogue = line.partition(' ')
        turns, pred, args = [], set(), []
        pieces = dialogue.split('|')
        for i, part in enumerate(pieces):
            speaker, rest = part[0], part[1:]
            text = ''
            while '[' in rest:
                prefix, _, tail = rest.partition('[')
                tag, end, rest = tail.partition(']')
                role, sep, value = tag.partition(':')
                require(end and sep and value, 'malformed markup')
                text += prefix
                lo = len(text.encode('utf-16-le')) // 2
                text += value
                span = (i, lo, len(text.encode('utf-16-le')) // 2)
                if role == 'p':
                    require(i == len(pieces) - 1, 'predicate outside final turn')
                    pred.add(span)
                else:
                    require(i < len(pieces) - 1, 'nonhistorical argument')
                    args.append((role, span))
            turns.append({'speaker': speaker, 'text': text + rest})
        require(len(pred) == int(group != 'empty') and (pred or not args), 'invalid target')
        rows.append((group, turns, pred, {(p, r, a) for p in pred for r, a in args}))
    require(len(rows) == frozen['scenarios'] == len({json.dumps(r[1]) for r in rows}),
            'dialogue count or uniqueness')
    return rows


def fraction(n, d):
    return round(n / d, 5) if d else None


def metrics(gold, actual):
    tp = len(gold.intersection(actual))
    return dict(tp=tp, fp=len(actual - gold), fn=len(gold - actual),
                p=fraction(tp, len(actual)), r=fraction(tp, len(gold)),
                f1=fraction(2 * tp, len(actual) + len(gold)))


def recompute(rows, results):
    """Relational oracle. Prefix keys with dialogue index before doing any joins."""
    ids = set(range(len(rows)))
    targets, truth, accepted, proposed, pool, bound = (set() for _ in range(6))
    for i, result in enumerate(results):
        _, turns, predicates, links = rows[i]
        last = len(turns) - 1
        targets.update((i, p) for p in predicates)
        truth.update((i, *key) for key in links)
        for collection, dest in [('candidates', proposed), ('events', accepted),
                                 ('argument_candidates', pool)]:
            for record in result[collection]:
                p = tuple(record['predicate'])
                if p[0] != last:
                    continue
                if dest is not pool:
                    dest.add((i, p))
                arguments = [record] if dest is pool else record.get('arguments', [])
                for arg in arguments:
                    span = tuple(arg['span'])
                    if span[0] in range(last):
                        (pool if dest is pool else bound).add((i, p, arg['role'], span))

    def cases(keys):
        return {k[0] for k in keys}

    def subset(keys, selected):
        return {k for k in keys if k[0] in selected}

    pos = cases(truth)
    neg = ids - pos
    bad = neg & cases(bound)
    visible = neg & cases(accepted & targets)
    exact = ids - cases(targets ^ accepted) - cases(truth ^ bound)

    def split(selected):
        return dict(metrics(subset(truth, selected), subset(bound, selected)),
                    n=len(selected), negative=len(selected & neg),
                    negative_bad=len(selected & bad), exact=len(selected & exact))

    absent = truth - bound
    no_proposal = {k for k in absent if k[:2] not in proposed}
    rejected = {k for k in absent - no_proposal if k[:2] not in accepted}
    remaining = absent - no_proposal - rejected
    errors = bound - truth
    off = {k for k in errors if k[:2] not in targets}
    extra_neg = subset(errors - off, neg)
    positive_errors = errors - off - extra_neg
    roles = {k[:3] for k in truth}
    wrong = {k for k in positive_errors if k[:3] in roles}
    negative_pool = {i for i, p, _, _ in pool if i in neg and (i, p) in accepted & targets}
    negative_links = {i for i, p, _, _ in bound if (i, p) in targets}
    rivals = {k[:3] for k in pool - truth}
    contested = {k for k in pool & truth if k[:2] in accepted and k[:3] in rivals}
    lost = {k[:3] for k in (pool - truth) & bound}
    rival_won = {k for k in contested - bound if k[:3] in lost}
    long_ids = {i for i in ids if len(rows[i][1][:-1]) >= 20}

    def by_role(keys, role):
        return {k for k in keys if k[2] == role}

    def by_speaker(keys, cross):
        return {k for k in keys if (rows[k[0]][1][-1]['speaker'] !=
                                    rows[k[0]][1][k[3][0]]['speaker']) == cross}

    speaker_split = {name: metrics(by_speaker(truth, cross), by_speaker(bound, cross))
                     for name, cross in [('same', False), ('different', True)]}
    return dict(
        cases=dict(n=len(ids), positive=len(pos), negative=len(neg),
                   positive_blank=len(pos - cases(bound)), positive_exact=len(pos & exact),
                   negative_bad=len(bad), negative_exact=len(neg & exact),
                   negative_visible=len(visible), negative_visible_bad=len(visible & bad),
                   wrong_cases=len(cases(errors)), exact=len(exact)),
        history=metrics(truth, bound), predicate=metrics(targets, accepted),
        proposal=metrics(targets, proposed), history_pool=metrics(truth, pool),
        proposal_width=fraction(len(proposed), len(ids)),
        wrong_per_emitted=fraction(len(errors), len(bound)),
        negative_bad_rate=fraction(len(bad), len(neg)),
        misses=dict(no_predicate_proposal=len(no_proposal), predicate_rejected=len(rejected),
                    no_offered_link=len(remaining - pool), offered_not_selected=len(remaining & pool)),
        errors=dict(off_target_predicate=len(off), negative_attachment=len(extra_neg),
                    wrong_span=len(wrong), extra_role=len(positive_errors - wrong)),
        competition=dict(attainable_with_rival=len(contested), won=len(contested & bound),
                         rival_selected=len(rival_won),
                         neither_selected=len(contested - bound - rival_won),
                         negative_offered=len(negative_pool),
                         negative_bound=len(negative_pool & negative_links)),
        by_history_length=dict(short=split(ids - long_ids), long=split(long_ids)),
        by_group={g: split({i for i in ids if rows[i][0] == g}) for g in {r[0] for r in rows}},
        by_role={r: metrics(by_role(truth, r), by_role(bound, r))
                 for r in {k[2] for k in truth | bound}}), speaker_split


def check_route(result, version):
    diag = result['diagnostics']
    expected = dict(route='s90-engine', mode='primary', route_mode='candidate',
                    selected='candidate', predicate_decoder='rank:competition',
                    segment_decoder='rank:segment-empty', role_decoder='rank:role-v3',
                    stages=dict.fromkeys(STAGES, 'RUN'), errors={}, missing_modules=[],
                    input_mutations=[])
    require(all(diag.get(k) == v for k, v in expected.items()), 'route drift')
    provenance = result['provenance']
    require(provenance['route'] == 's90-engine' and provenance['mode'] == 'primary'
            and version == result['engine_version'] == provenance['artifact'], 'version drift')


def replay():
    """One direct reference pass followed by a separately observed frozen paired run."""
    rows = independently_read()
    baseline = json.loads(REFERENCE.read_bytes())
    current = json.loads(CURRENT.read_bytes())
    real_decode, lookup = decoder.decode_dialogue, link.coefficients
    require(current == lookup('role_rank'), 'runtime role drift')
    same = current == baseline
    results = []

    def reference(name):
        return baseline if name == 'role_rank' else lookup(name)

    with nullcontext() if same else patch.object(link, 'coefficients', reference):
        for _, turns, _, _ in rows:
            results.append(real_decode([dict(t) for t in turns], route='s90-engine'))
    version = results[0]['engine_version']
    for result in results:
        check_route(result, version)
    scores, speaker_split = recompute(rows, results)
    observed = []

    def observe(turns, **kwargs):
        arm, index = divmod(len(observed), len(rows))
        expected = rows[index][1]
        require(kwargs == {'route': 's90-engine'} and turns == expected, 'input drift')
        override = arm == 1 if same else arm != 1
        fn = link.coefficients
        require((fn is not lookup) == override, 'wrong override arm')
        before = fn.call_count if override else 0
        result = real_decode(turns, **kwargs)
        if override:
            require(fn.call_count == before + 1 and fn.call_args.args == ('role_rank',),
                    'role override count per dialogue')
        require(turns == expected, 'input mutation')
        check_route(result, version)
        if same or override:
            require(all(result[key] == results[index][key]
                        for key in ('events', 'candidates', 'argument_candidates')),
                    'per-dialogue reference output drift')
        observed.append(result)
        return result

    with patch.object(decoder, 'decode_dialogue', observe):
        paired = ev.evaluate(REFERENCE)
    require(link.coefficients is lookup and current == lookup('role_rank'), 'override leaked')
    arms = ['baseline'] + ([] if same else ['current']) + ['comparison']
    require(len(observed) == len(arms) * len(rows), 'wrong call count')
    for n, name in enumerate(arms):
        batch = observed[n * len(rows):(n + 1) * len(rows)]
        actual, _ = recompute(rows, batch)
        require(actual == paired[name]['metrics'], 'independent score mismatch')
        if name != 'current':
            require(scores == actual, 'reference arm mismatch')
    require(not any(paired['comparison_vs_baseline'].values()), 'nonzero reference delta')
    return dict(metrics=scores, by_argument_vs_query_speaker=speaker_split, engine=version,
                direct_calls=len(results), paired_calls=len(observed),
                baseline_matches_current=same, comparison_vs_baseline=paired['comparison_vs_baseline'])


P, Q = (2, 0, 1), (2, 1, 2)
A, B, C = (0, 0, 1), (1, 0, 1), (2, 2, 3)
HIT, RIVAL, EXTRA, OFF = (P, 'actor', A), (P, 'actor', B), (P, 'theme', A), (Q, 'actor', A)


def probe(*links, targets=(P,)):
    return ev.Probe('test', (('甲', 'a'), ('乙', 'b'), ('乙', 'xyz')),
                    frozenset(targets), frozenset(links))


def output(*links, accepted=(P,), offered=(), proposals=(P,)):
    return ev.Output(*map(frozenset, (proposals, offered, accepted, links)))


def response(**changes):
    diag = dict(route='s90-engine', mode='primary', route_mode='candidate', selected='candidate',
                stages=dict.fromkeys(STAGES, 'RUN'), errors={}, missing_modules=[], input_mutations=[],
                predicate_decoder='rank:competition', segment_decoder='rank:segment-empty',
                role_decoder='rank:role-v3')
    diag.update(changes)
    return dict(engine_version='v', diagnostics=diag, events=[], candidates=[], argument_candidates=[],
                provenance=dict(route='s90-engine', mode='primary', artifact='v'))


class FreezeTests(unittest.TestCase):
    def test_independent_inputs_and_gold(self):
        rows = independently_read()
        frozen, _ = ev.verify_freeze()
        self.assertEqual(len(rows), 36)
        for (group, turns, pred, truth), row in zip(rows, frozen, strict=True):
            self.assertTrue((group, turns, pred, truth) ==
                            (row.group, row.inputs(), row.predicates, row.links))
        self.assertEqual(Counter(len(r[3]) for r in rows), {0: 15, 1: 20, 2: 1})
        self.assertEqual(sum(len(r[1]) > 20 for r in rows), 6)

    def test_drift_aborts_before_decode(self):
        frozen = json.loads(MANIFEST.read_bytes())
        for field in ('evaluator_sha256', 'corpus_sha256', 'baseline_sha256', 'scenarios'):
            with self.subTest(field=field), patch.object(ev, 'FREEZE') as manifest, \
                    patch.object(decoder, 'decode_dialogue') as decode:
                manifest.read_bytes.return_value = json.dumps(dict(frozen, **{field: 0})).encode()
                with self.assertRaises(ValueError):
                    ev.evaluate()
                decode.assert_not_called()

    def test_reject_bad_markup_and_repeated_dialogues(self):
        for value in ('x 甲[p:a]|乙b', 'x 甲a|乙[actor:b][p:c]', 'empty 甲[theme:a]|乙b',
                      'x 甲[bad:a]|乙[p:b]', 'x 甲a|乙[p:b][p:c]', 'x 甲a|乙[p:b'):
            with self.assertRaises(ValueError):
                ev.parse(value)
        with patch.object(ev, '_PROBES', 'a 甲x|乙[p:y]\nb 甲[actor:x]|乙[p:y]'):
            with self.assertRaises(ValueError):
                ev.probes()

    def test_invalid_weight_heads_types_and_values(self):
        for head in ({}, {'bias': True}, {'bias': '0'}, {'bias': float('nan')},
                     {'bias': 0, 'x': float('inf')}, []):
            with patch.object(Path, 'read_bytes', return_value=json.dumps(
                    dict(local={'bias': 0}, history=head)).encode()):
                with self.assertRaises(ValueError):
                    ev.load_weights(REFERENCE)
        with patch.object(Path, 'read_bytes', return_value=b'{"local":{"bias":0}}'):
            with self.assertRaises(ValueError):
                ev.load_weights(REFERENCE)

    def test_direct_reference_and_paired_route(self):
        report = replay()
        self.assertEqual(report['metrics']['history'], dict(tp=1, fp=34, fn=21,
                                                            p=.02857, r=.04545, f1=.03509))
        self.assertEqual(report['by_argument_vs_query_speaker']['different']['fn'], 14)
        self.assertEqual(report['metrics']['cases']['negative_bad'], 6)


class ScoreTests(unittest.TestCase):
    def test_utf16_astral_before_and_inside_each_span(self):
        row = ev.parse('x 甲😀[actor:𠀀a][theme:b]|乙😀x[p:y😀]')
        p = (1, 3, 6)
        self.assertEqual(row.predicates, {p})
        self.assertEqual(row.links, {(p, 'actor', (0, 2, 5)), (p, 'theme', (0, 5, 6))})
        bad = (p, 'actor', (0, 2, 4))
        self.assertEqual(ev.score([row], [output(bad, accepted=[p])])['history']['tp'], 0)

    def test_final_only_includes_both_speakers_and_off_target(self):
        def arg(p, span):
            return dict(predicate=list(p), role='actor', span=list(span))

        pool = [arg(P, A), arg(P, B), arg(P, C), arg(Q, A), arg(B, A), arg(P, A)]
        result = dict(argument_candidates=pool, candidates=[arg(p, A) for p in [B, P, Q]],
                      events=[dict(predicate=p, arguments=[a for a in pool[:-1]
                                                          if tuple(a['predicate']) == p])
                              for p in [B, P, Q]])
        actual = ev.extract(result, 2)
        self.assertEqual(actual, output(HIT, RIVAL, OFF, offered=[HIT, RIVAL, OFF],
                                        proposals=[P, Q], accepted=[P, Q]))

    def test_micro_and_error_partition(self):
        rows = [probe(HIT, EXTRA), probe(HIT), probe(), probe()]
        preds = [output(HIT, EXTRA), output(RIVAL, EXTRA), output(HIT), output(OFF, accepted=[Q])]
        m = ev.score(rows, preds)
        self.assertEqual(m['history'], dict(tp=2, fp=4, fn=1, p=.33333, r=.66667, f1=.44444))
        self.assertEqual(set(m['errors'].values()), {1})
        self.assertEqual(m['cases']['wrong_cases'], 3)
        self.assertEqual(m['cases']['positive_exact'], 1)
        self.assertEqual(m['wrong_per_emitted'], .66667)

    def test_negative_denominator_includes_missed_and_empty_targets(self):
        rows = [probe(), probe(), probe(), probe(targets=[]), probe(targets=[]), probe(HIT)]
        preds = [output(HIT, EXTRA, offered=[HIT]), output(OFF, accepted=[Q]),
                 output(accepted=[]), output(accepted=[]), output(HIT), output(HIT)]
        m = ev.score(rows, preds)
        self.assertEqual(m['negative_bad_rate'], .6)
        self.assertEqual(m['cases']['negative_visible'], 1)
        self.assertEqual(m['cases']['negative_bad'], 3)
        self.assertEqual(m['cases']['negative_exact'], 1)
        self.assertEqual(m['competition']['negative_offered'], 1)
        self.assertEqual(m['competition']['negative_bound'], 1)
        self.assertIsNone(ev.score([probe(HIT)], [output()])['negative_bad_rate'])
        self.assertIsNone(ev.score([probe()], [output()])['history']['f1'])

    def test_rivals_condition_on_acceptance_offered_truth_and_same_slot(self):
        pool = [HIT, RIVAL]
        preds = [output(HIT, offered=pool), output(RIVAL, offered=pool), output(offered=pool),
                 output(accepted=[], offered=pool), output(offered=[HIT, EXTRA, OFF]),
                 output(offered=[RIVAL]), output(HIT, offered=[HIT, HIT])]
        m = ev.score([probe(HIT)] * len(preds), preds)
        self.assertEqual(m['competition'], dict(attainable_with_rival=3, won=1, rival_selected=1,
                                                neither_selected=1, negative_offered=0, negative_bound=0))

    def test_miss_priority_and_history_boundary(self):
        rows = [ev.parse('x 甲[actor:a]|' + '乙b|' * n + '乙[p:x]') for n in (18, 18, 18, 19)]
        first, last = rows[0].predicates, rows[-1].predicates
        preds = [output(proposals=[], accepted=[]), output(proposals=first, accepted=[]),
                 output(proposals=first, accepted=first),
                 output(proposals=last, accepted=last, offered=rows[-1].links)]
        m = ev.score(rows, preds)
        self.assertEqual(m['misses'], dict(no_predicate_proposal=1, predicate_rejected=1,
                                          no_offered_link=1, offered_not_selected=1))
        self.assertEqual(m['by_history_length']['long']['n'], 1)

    def test_pair_deltas_do_not_cancel_or_truncate(self):
        rows = [probe(HIT)] * 2
        left = [output(HIT), output(OFF, accepted=[Q])]
        right = [output(RIVAL), output(HIT)]
        self.assertEqual(ev.compare(rows, left, right),
                         dict(changed_predicates=1, changed_links=2, gained_hits=1,
                              lost_hits=1, added_errors=1, removed_errors=1))
        with self.assertRaises(ValueError):
            ev.compare(rows, left, right[:1])
        with self.assertRaises(ValueError):
            ev.score(rows, left[:1])

    def test_nearest_rank(self):
        self.assertEqual(ev.latency(list(range(36, 0, -1))), dict(p50=18, p95=35, p99=36))


class GuardTests(unittest.TestCase):
    def test_reject_degraded_route(self):
        variants = [dict(route='s90-integrated'), dict(mode='shadow'), dict(route_mode='baseline'),
                    dict(selected='empty'), dict(role_decoder='joint'), dict(stages={}),
                    dict(errors={'joint': 'failure'}), dict(missing_modules=['predicate']),
                    dict(input_mutations=['argument'])]
        for stage in STAGES:
            variants.append(dict(stages={**dict.fromkeys(STAGES, 'RUN'), stage: 'NOT_RUN'}))
        for change in variants:
            with self.subTest(change=change), patch.object(decoder, 'decode_dialogue',
                                                          return_value=response(**change)):
                with self.assertRaisesRegex(RuntimeError, 'degraded'):
                    ev.predict(probe().inputs())

    def test_independent_guard_rejects_changed_subroute_or_paired_version(self):
        for change in (dict(predicate_decoder='fusion'), dict(segment_decoder=None)):
            with self.assertRaisesRegex(AssertionError, 'route drift'):
                check_route(response(**change), 'v')
        with self.assertRaisesRegex(AssertionError, 'version drift'):
            check_route(response(), 'other')

    def test_version_drift_inside_arm(self):
        with patch.object(ev, 'predict', side_effect=[response(), dict(response(), engine_version='w')]):
            with self.assertRaisesRegex(RuntimeError, 'version drift'):
                ev.run([probe()] * 2, ({}, 'ref', 0), override=False)

    def test_override_only_role_rank_and_restore_on_exception(self):
        original = link.coefficients
        weights = {'local': {'bias': 1}, 'history': {'bias': 0}}
        other = original('competition')

        def fail(turns):
            self.assertIs(link.coefficients('role_rank'), weights)
            self.assertIs(link.coefficients('competition'), other)
            raise RuntimeError('stop')

        with patch.object(ev, 'predict', fail), self.assertRaisesRegex(RuntimeError, 'stop'):
            ev.run([probe()], (weights, 'ref', 0), override=True)
        self.assertIs(link.coefficients, original)

    def test_missing_or_repeated_role_read_aborts(self):
        original = link.coefficients
        for count in (0, 2):
            def predict(turns):
                for _ in range(count):
                    link.coefficients('role_rank')
                return response()

            with patch.object(ev, 'predict', predict), self.assertRaisesRegex(RuntimeError, 'override'):
                ev.run([probe()], ({}, 'ref', 0), override=True)
            self.assertIs(link.coefficients, original)

    def test_distinct_arms_both_paired_to_reference(self):
        def artifact(n):
            return ({'local': {'bias': 0}, 'history': {'bias': n}}, str(n), 1)

        calls = []

        def decode(turns, *, route):
            self.assertEqual(route, 's90-engine')
            arm = link.coefficients('role_rank')['history']['bias']
            calls.append(arm)
            args = [dict(role='actor', span=A if arm == 1 else B)] if arm else []
            return dict(response(), events=[dict(predicate=P, arguments=args)])

        with patch.object(ev, 'verify_freeze', return_value=([probe(HIT)], artifact(1))), \
                patch.object(ev, 'load_weights', side_effect=[artifact(0), artifact(2)]), \
                patch.object(ev, 'digest', return_value='0'), \
                patch.object(link, 'coefficients', return_value=artifact(0)[0]), \
                patch.object(decoder, 'decode_dialogue', decode):
            report = ev.evaluate(REFERENCE)
        self.assertEqual(calls, [1, 0, 2])
        self.assertFalse(report['baseline_matches_current'])
        self.assertEqual([report[k]['patched'] for k in ('baseline', 'current', 'comparison')],
                         [True, False, True])
        self.assertEqual(report['current_vs_baseline']['lost_hits'], 1)
        self.assertEqual(report['comparison_vs_baseline']['lost_hits'], 1)
        self.assertEqual(report['comparison_vs_baseline']['added_errors'], 1)

    def test_runtime_or_disk_drift(self):
        with patch.object(link, 'coefficients', return_value={}), patch.object(ev, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'runtime coefficients drift'):
                ev.evaluate()
            run.assert_not_called()
        digest = ev.digest
        with patch.object(ev, 'digest', side_effect=lambda p: 'changed' if p == CURRENT else digest(p)), \
                patch.object(ev, 'run', return_value=({}, [])), patch.object(ev, 'compare'):
            with self.assertRaisesRegex(RuntimeError, 'weights changed'):
                ev.evaluate()

    def test_cli_failure_suppresses_details_and_scores(self):
        out, err = StringIO(), StringIO()
        with patch.object(sys, 'argv', ['eval_links18.py']), redirect_stdout(out), \
                redirect_stderr(err), patch.object(ev, 'evaluate', side_effect=RuntimeError('detail')):
            with self.assertRaises(SystemExit) as stopped:
                ev.main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertEqual(out.getvalue(), '')
        self.assertNotIn('detail', err.getvalue())
        self.assertIn('no scores published', err.getvalue())


if __name__ == '__main__':
    unittest.main()
