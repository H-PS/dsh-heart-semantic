"""Test the archived scorer and the independent cross-check, never the changing engine."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest import TestCase

from scripts import audit_experience24 as frozen, recount_experience25 as check


class ExperienceRecount(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = check.expected(json.loads(check.CASES.read_bytes()))
        cls.new = json.loads((check.DIR / 'EXPERIENCE25-after.json').read_bytes())

    def test_independent_label_reader_and_versions(self):
        labels = list(frozen.cases())
        self.assertEqual(len(labels), 42)
        self.assertEqual(len(self.ref), len(labels))
        for name, kind, group, journal, active, targets in labels:
            self.assertEqual(self.ref[name], (kind, group, active[1]['text'] if targets else '',
                                              active[-1]['text'], targets))
            if kind == 'corrected':
                self.assertNotEqual(active[1]['text'], journal[1]['text'])
            if group == 'removed':
                self.assertEqual([m['id'] for m in active], ['visitor', 'current'])

    def test_label_repetition_and_surrogate_pairs(self):
        annotated = '🐇他[-跑]了，我也[+跑]了。'
        text, anchors = check.parse(annotated)
        self.assertEqual((text, anchors), frozen.targets(annotated, 1))
        self.assertEqual([a['predicate'] for a in anchors], [[1, 3, 4], [1, 8, 9]])
        self.assertEqual(check.slice_text(text, [1, 0, 2]), '🐇')
        for bad in ('[', '无标注', '[-]', '[?跑]', '[+停[-步]]', ']', '[-走'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.parse(bad)
        for span in ([1, 0, 1], [True, 0, 2], [0, 0, 2], [1, 0, 20], [1, 3, 3]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                check.slice_text(text, span)

    def test_reject_unhealthy_candidate(self):
        def build(journal, **kwargs):
            peer_excluded = [dict(text=m['text'], speaker=frozen.SELF) for m in journal[1:]]
            return fake.analyze_dialogue(peer_excluded, dict(mode='candidate', self_speaker=frozen.SELF))

        fake = SimpleNamespace(build_shadow=build, analyze_dialogue=lambda *_: dict(
            diagnostics=dict(selected='candidate', input_mutations=[], errors={}, role_decoder='other')))
        with self.assertRaisesRegex(AssertionError, 'degraded route'):
            frozen.observe(fake, next(frozen.cases()))

    def test_untrusted_rows_fail_recount(self):
        for what in ('duplicate', 'summary', 'cost', 'foreign', 'link', 'labels', 'self_reports'):
            changed = deepcopy(self.new)
            rows = changed['rows']
            row = next(r for r in rows if r['pas'])
            if what == 'duplicate':
                rows[-1] = rows[0]
            elif what == 'summary':
                changed['summary']['self']['life'] += 1
            elif what == 'cost':
                row['used_utf16'] += 1
            elif what == 'foreign':
                row['core'][0][0] = 0
            elif what == 'link':
                row['life'] = []
            elif what == 'labels':
                row['anchors'][0]['personal'] = False
            else:
                row['self_reports'] = None
            with self.subTest(what=what), self.assertRaises(ValueError):
                check.recount(changed, self.ref)

    def test_pins_and_byte_replays(self):
        expected = {
            'before': '2a74bfbc2d471671afffe32eb741ba123b1129ec667987bf43691fc56d047145',
            'after-pin': '694830c3f3109c25d92391da6519a78bbd97135ee8d4c0ad2adf4068782da791',
            'after': 'e5dac0ca70f1a49ad9f8c5f61887f3402ee66056593866bb4bb2b9675817b391',
        }
        for report, digest in expected.items():
            raw = (check.DIR / f'EXPERIENCE25-{report}.json').read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), digest)
        with self.assertRaisesRegex(ValueError, 'input drift before scoring'):
            frozen.run({})

    def test_paired_transitions_keep_message_and_predicate_separate(self):
        paired = check.main()
        self.assertEqual(paired['pairs'], 42)
        contrasts = paired['transitions']
        self.assertEqual(contrasts['self']['allow_life'], dict(retained=11, absent=2))
        self.assertEqual(contrasts['mixed']['deny_life'], dict(lost=1, absent=5))
        self.assertEqual(contrasts['mixed']['allow_life'], dict(retained=4, absent=2))
        self.assertEqual(contrasts['mixed']['pas'], dict(absent=6))
        self.assertEqual(contrasts['nonself']['deny_life'], dict(retained=1, absent=18))
        self.assertEqual(contrasts['removed']['pas'], dict(absent=4))
