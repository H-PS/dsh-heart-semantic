from collections import Counter
from unittest import TestCase

from scripts import audit_history75 as audit


class TerminalEdits(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.turns = next(turns for turns, _, name, _ in audit.corpus() if name == 'emoji')
        cls.before = audit.study.peer73.analyze(cls.turns, dyad=audit.DYAD)
        cls.offers = audit.study.graph(cls.turns, cls.before, audit.DYAD)

    def project(self, arm):
        return audit.study.project(self.turns, self.before, self.offers, arm, dyad=audit.DYAD)

    def test_frozen_denominators_and_coordinates(self):
        self.assertEqual(Counter((len(turns), allowed) for turns, _, _, allowed in audit.corpus()),
                         {(length, allowed): 24 if allowed else 120
                          for length in (3, 20, 50) for allowed in (True, False)})
        self.assertEqual(audit.locate(self.turns, '没有'), (2, 4, 6))
        for name in ('engine', 'graph', 'projection', 'peer'):
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.run(extensions={name: None})

    def test_partial_changes_are_not_folds(self):
        for arm, action in (('peer', 'unchanged'), ('cue', 'boundary'), ('strip', 'strip'),
                            ('cue_strip', 'boundary_strip'), ('anchored', 'fold')):
            with self.subTest(arm=arm):
                self.assertEqual(audit.observe(self.turns, self.before, self.project(arm)), (True, action))

    def test_reject_privilege_and_provenance_changes_on_partial_edits(self):
        for arm in ('cue', 'strip', 'cue_strip', 'fold'):
            for field, value in (('memory_eligible', True), ('unresolved', False), ('source', 'speaker'),
                                 ('source_span', [2, 0, 2]), ('cancelled', True)):
                with self.subTest(arm=arm, field=field):
                    after = self.project(arm)
                    after['events'][-1][field] = value
                    with self.assertRaises(ValueError):
                        audit.observe(self.turns, self.before, after)

    def test_unwitnessed_removal_and_hidden_changes(self):
        for arm in ('peer', 'fold'):
            after = self.project(arm)
            after['events'] = [event for event in after['events'] if event['predicate'][0] < 2]
            after['triples'] = [edge for edge in after['triples'] if edge['predicate'][0] < 2]
            with self.assertRaises(ValueError):
                audit.observe(self.turns, self.before, after)
        for field in ('argument_candidates', 'candidates', 'triples', 'events'):
            after = self.project('cue')
            after[field].pop(0)
            with self.assertRaises(ValueError):
                audit.observe(self.turns, self.before, after)
