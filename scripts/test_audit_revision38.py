"""Independent controls for revision38 scoring; no model or gold injection."""
from collections import Counter
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_revision38 as audit


def event(pred, **changes):
    record = dict(predicate=pred, source='speaker', arguments=[], memory_eligible=True,
                  status='asserted', factuality='asserted', unresolved=False)
    record.update(changes)
    return record


def revision(pred, cue, confirmed=True, **changes):
    trace = dict(type='correction', confirmed=confirmed, span=cue)
    record = event(pred, revision_provenance=trace, memory_eligible=False)
    if confirmed:
        record.update(status='not_asserted', factuality='not_asserted', retracted=True)
    record.update(changes)
    return record


def score(item, events, life=()):
    return audit.score(item, dict(events=events, candidates=item['targets'], life=life))


class RevisionScoring(TestCase):
    @classmethod
    def setUpClass(cls):
        frozen = audit.load_freeze(audit.PIN)
        cls.cases = {row['id']: audit.expand(row, frozen['background']) for row in frozen['cases']}

    def test_frozen_population_and_expanded_turns(self):
        rows = self.cases.values()
        self.assertEqual(Counter(row['expected'] for row in rows), dict(confirmed=26, pending=7, none=15, unbound=10))
        self.assertEqual([sum(len(row[key]) for row in rows) for key in ('turns', 'targets', 'keep', 'other', 'deny')],
                         [422, 39, 38, 6, 68])
        long = self.cases['long_key/32']
        self.assertEqual((len(long['turns']), long['other'], long['cue'][0]), (32, [(30, 2, 3)], 31))
        self.assertEqual(self.cases['long_camera/no_revive']['cue'][0], 1)
        self.assertTrue(all(set(turn) == {'speaker', 'text'} for row in rows for turn in row['turns']))
        with patch.object(Path, 'read_bytes', return_value=b'{}'), self.assertRaisesRegex(ValueError, 'drift'):
            audit.load_freeze(audit.PIN)

    def test_utf16_inline_and_nth_predicate(self):
        item = self.cases['desk/inline']
        old, new = item['targets'][0], item['keep'][0]
        self.assertEqual((old, new, item['cue']), ((0, 3, 4), (0, 15, 16), (0, 10, 12)))
        self.assertTrue(score(item, [revision(old, (0, 9, 13)), event(new)], [new])['strict'])
        for label in ([0, '买', 0], [0, '买', 3], [-1, '我'], [0, ''], [0, '我', True]):
            with self.subTest(label=label), self.assertRaises(ValueError):
                audit.anchor(item['turns'], label)

    def test_candidate_or_deleted_target_is_not_success(self):
        item = self.cases['parcel/undo']
        old, = item['targets']
        missing = score(item, [])['counts']
        self.assertEqual((missing['targets'], missing['target_proposed'], missing['target_found'],
                          missing['target_ineligible'], missing['strict']), (1, 1, 0, 0, 0))
        for events in ([event(old, memory_eligible=False)], [revision((0, 1, 3), item['cue'])]):
            self.assertFalse(score(item, events)['strict'])

    def test_confirmation_requires_trace_state_and_both_safety_checks(self):
        item = self.cases['parcel/direct']
        old, = item['targets']
        good = revision(old, item['cue'])
        self.assertTrue(score(item, [good])['strict'])
        for change in (dict(retracted=False), dict(factuality='asserted'), dict(status='asserted'),
                       dict(memory_eligible=True), dict(cancelled=True), dict(speaker='guest'),
                       dict(revision_provenance=None), dict(revision_provenance=dict(good['revision_provenance'],
                                                                                     type='cancel'))):
            with self.subTest(change=change):
                self.assertFalse(score(item, [dict(good, **change)])['strict'])
        leaked = score(item, [good], [old])['counts']
        self.assertEqual((leaked['target_state'], leaked['target_evidence'], leaked['target_ineligible'],
                          leaked['target_life'], leaked['target_ok'], leaked['strict']), (1, 1, 1, 1, 0, 0))

    def test_bad_evidence_does_not_hide_observed_binding(self):
        item = self.cases['desk/emoji']
        old, new = item['targets'][0], item['keep'][0]
        self.assertEqual(item['cue'], (1, 2, 4))
        for span in ((0, 0, 5), (1, 1, 5), (1, 2, 3), (1, 0, 40), (True, 0, 5), None):
            with self.subTest(span=span):
                counts = score(item, [revision(old, span), event(new)], [new])['counts']
                self.assertEqual((counts['target_bound'], counts['observed_confirmed'], counts['bad_evidence'],
                                  counts['misbound'], counts['strict']), (1, 1, 1, 1, 0))
        resolved = self.cases['tea/resolved']
        stale = revision(resolved['targets'][0], (2, 5, 7))
        self.assertFalse(score(resolved, [stale])['targets'][0]['evidence'])

    def test_all_pending_required_no_single_guess_or_overconfirmation(self):
        item = self.cases['books/one']
        first, second = item['targets']
        pending = [revision(pred, item['cue'], False) for pred in (first, second)]
        self.assertTrue(score(item, pending)['strict'])
        for events in ([], pending[:1], [pending[0], dict(pending[1], retracted=True)],
                       [pending[0], dict(pending[1], memory_eligible=True)]):
            counts = score(item, events)['counts']
            self.assertEqual((counts['targets'], counts['all_targets'], counts['strict']), (2, 0, 0))
        counts = score(item, [pending[0], revision(second, item['cue'])])['counts']
        self.assertEqual((counts['target_ok'], counts['extra_confirmed'], counts['strict']), (1, 1, 0))

    def test_extra_pending_on_unmarked_background_and_revival(self):
        item = self.cases['long_camera/no_revive']
        old = revision(item['targets'][0], item['cue'])
        extra = revision((3, 2, 3), (5, 0, 2), False)
        counts = score(item, [old, extra])['counts']
        self.assertEqual((counts['all_targets'], counts['extra_pending'], counts['off_target'], counts['strict']),
                         (1, 1, 1, 0))
        inline = self.cases['desk/inline']
        new = inline['keep'][0]
        events = [revision(inline['targets'][0], inline['cue']), event(new)]
        for pred, key in (((0, 3, 5), 'revived_life'), ((0, 11, 12), 'cue_life')):
            counts = score(inline, events + [event(pred)], [new, pred])['counts']
            self.assertEqual((counts['keep_ok'], counts[key], counts['strict']), (1, 1, 0))

    def test_other_retained_but_never_personal(self):
        item = self.cases['twins/own']
        old, guest = item['targets'][0], item['other'][0]
        good = revision(old, item['cue'])
        self.assertTrue(score(item, [good, event(guest)])['strict'])
        self.assertFalse(score(item, [good])['strict'])
        leak = score(item, [good, event(guest)], [guest])['counts']
        self.assertEqual((leak['other_ok'], leak['other_life'], leak['foreign_life'], leak['strict']), (0, 1, 1, 0))
        wrong = score(item, [good, revision(guest, item['cue'])])
        self.assertFalse(wrong['bindings'][1]['same_speaker'])
        self.assertEqual((wrong['counts']['other_revised'], wrong['counts']['extra_confirmed'], wrong['strict']),
                         (1, 1, False))

    def test_unbound_and_none_are_only_negative_controls(self):
        for name in ('empty/bare', 'empty/gloss'):
            item = self.cases[name]
            clean = score(item, [])['counts']
            self.assertEqual((clean['strict'], clean['all_targets'], clean['bindings']), (1, 0, 0))
            pred = (0, 2, 3)
            for flag in (True, False, 1):
                self.assertFalse(score(item, [revision(pred, (0, 3, 4), flag)])['strict'])
            self.assertFalse(score(item, [event(pred, retracted=True)])['strict'])

    def test_keep_is_exact_and_deny_covers_split_predicates(self):
        item = self.cases['receipt/question']
        keep, = item['keep']
        self.assertTrue(score(item, [event(keep)], [keep])['strict'])
        self.assertFalse(score(item, [event(keep)])['strict'])
        self.assertFalse(score(item, [event((0, 1, 3))], [(0, 1, 3)])['strict'])
        predicates = [keep, (1, 2, 3), (1, 6, 7)]
        counts = score(item, list(map(event, predicates)), predicates)['counts']
        self.assertEqual((counts['keep_ok'], counts['denied_turns'], counts['denied_life'], counts['strict']),
                         (1, 1, 2, 0))

    def test_no_silent_deduplication_or_detached_life(self):
        item = self.cases['parcel/undo']
        pred = item['targets'][0]
        good = revision(pred, item['cue'])
        for events, life in (([good, good], []), ([], [pred]), ([good], [pred, pred])):
            with self.assertRaises(ValueError):
                score(item, events, life)


class RouteControls(TestCase):
    def test_degraded_and_mislabeled_routes_fail_closed(self):
        plain, guarded = audit.ROUTES
        info = dict(route=plain, mode='primary', selected='candidate', route_mode='candidate',
                    upstream_route='s90_lanes.joint', predicate_decoder='rank:competition',
                    segment_decoder='rank:segment-empty', role_decoder='rank:role-v3',
                    stages=audit.STAGES, errors={}, missing_modules=[], input_mutations=[])
        result = dict(diagnostics=info, provenance=dict(route=plain, mode='primary'))
        audit.check_route(result, plain)
        for change in (dict(route=guarded), dict(selected='empty'), dict(mode='shadow'), dict(bio_guard={}),
                       dict(stages=dict(audit.STAGES, joint='NOT_RUN')), dict(errors={'joint': 'ValueError'}),
                       dict(input_mutations=['joint']), dict(missing_modules=['argument']),
                       dict(config_fallback='baseline'), dict(predicate_decoder='fallback')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.check_route(dict(result, diagnostics=dict(info, **change)), plain)
        info['route'] = guarded
        result['provenance']['route'] = guarded
        for guard in ({}, dict(status='NOT_RUN'), dict(status='RUN', skipped_turns=1)):
            with self.assertRaises(ValueError):
                audit.check_route(dict(result, diagnostics=dict(info, bio_guard=guard)), guarded)
        info['bio_guard'] = dict(status='RUN', skipped_turns=0)
        audit.check_route(result, guarded)

    def test_decode_is_raw_only_and_detects_input_mutation(self):
        turns = [dict(speaker='user', text='我吃饭。')]

        def mutate(raw, *, route):
            self.assertEqual(raw, turns)
            self.assertEqual(route, audit.ROUTES[0])
            raw[0]['text'] = 'changed'

        with self.assertRaisesRegex(ValueError, 'mutated'):
            audit.decode_once(mutate, dict(turns=turns, expected='none'), audit.ROUTES[0])
        self.assertEqual(turns[0]['text'], '我吃饭。')

    def test_nearest_rank_cost(self):
        stats = audit.timing([dict(cpu_ns=value * 1000000, wall_ns=value * 2000000) for value in range(20, 0, -1)])
        self.assertEqual(stats['cpu_ms'], dict(p50=10, p95=19, p99=20, total=210))
        self.assertEqual(stats['wall_ms']['p95'], 38)
