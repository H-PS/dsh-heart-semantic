"""Identity-only controls for the history73 gate. No production participants."""
from random import Random
from unittest import TestCase

from scripts import study_history73 as m


def offline(people, updates, source, end):
    """Independent latest-revision interval oracle using only the target prefix."""
    candidates = {k: v for k, v in updates.items() if k <= end}
    if not candidates or people[end] == people[end-1]:
        return False
    version = max(b.version for b in candidates.values())
    indexes = [k for k, v in candidates.items() if v.version == version]
    pairs = {candidates[k].pair for k in indexes}
    return bool(len(pairs) == 1 and None not in pairs and min(indexes) <= source
                and set(people[min(indexes):end+1]) <= next(iter(pairs)))


class CausalMembership(TestCase):
    def test_identity_and_version_validation(self):
        for bad in (('A', 'B'), frozenset('A'), frozenset(('A', ' ')), frozenset(('A', 3))):
            with self.assertRaises(ValueError):
                m.Binding(1, bad)
        for value in (0, True, 1.0):
            with self.assertRaises(ValueError):
                m.Binding(value, m.PAIR)
        for args in [(True, 'A'), (0, ' '), (0, True), (0, 'A', m.PAIR)]:
            with self.assertRaises(ValueError):
                m.State().step(*args)

    def test_rebinding_cannot_use_old_pronoun(self):
        bound, next_pair = m.Binding(1, m.PAIR), m.Binding(2, m.PAIR)
        self.assertTrue(m.allowed('ABA', {0: bound, 1: bound}, 0, 2, 'versioned'))
        self.assertFalse(m.allowed('ABA', {0: bound, 1: next_pair}, 0, 2, 'versioned'))
        self.assertTrue(m.allowed('ABA', {0: bound, 1: next_pair}, 1, 2, 'versioned'))
        self.assertFalse(m.allowed('ABB', {0: bound}, 1, 2, 'versioned'))

    def test_rolling_tail_must_carry_closed_state(self):
        original = m.Binding(1, m.PAIR)
        checkpoint = m.State().step(0, 'A', original).step(1, 'C')
        for i in range(2, 50):
            checkpoint = checkpoint.step(i, 'B' if i % 2 else 'A', original)
            self.assertIsNone(checkpoint.start)
        self.assertEqual(checkpoint.step(50, 'A', m.Binding(2, m.PAIR)).start, 50)

    def test_prescribed_schedules_and_causal_baselines(self):
        cases = list(m.controls())
        self.assertEqual((len(cases), sum(valid for _, _, valid in cases)), (64, 24))
        for name, args, valid in cases:
            self.assertEqual(offline(*args), valid, name)
            self.assertEqual(m.allowed(*args, 'versioned'), valid, name)
            if name == 'suffix':
                self.assertFalse(m.allowed(*args, 'window'))
                self.assertTrue(m.allowed(*args, 'sticky'))
            if name == 'expired_outside_tail':
                self.assertTrue(m.allowed(*args, 'local'))
                self.assertFalse(m.allowed(*args, 'sticky'))

    def test_replay_against_offline_intervals(self):
        rng = Random(73)
        for n in (20, 50):
            for _ in range(100):
                people = rng.choices('AABC', k=n)
                updates = {i: m.Binding(rng.randrange(1, n), rng.choice((None, m.PAIR, frozenset('AC'))))
                           for i in range(n) if rng.random() < .25}
                for t in range(1, n):
                    for source in range(max(0, t-2), t):
                        goal = offline(people, updates, source, t)
                        self.assertEqual(m.allowed(people, updates, source, t, 'versioned'), goal)
                        self.assertEqual(m.allowed(people[:t+1], updates, source, t, 'versioned'), goal)
