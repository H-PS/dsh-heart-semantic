"""Regression, stress and offline recount for the isolated RECOVERY78 study."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest import TestCase

from scripts import study_recovery78 as r


class Recovery(TestCase):
    def setUp(self):
        self.saved = {allow: (prefix, tail) for name, allow, prefix, tail in r.cases()
                      if name == 'saved'}
        self.prefix, self.tail = self.saved[True]
        self.pin, self.blob = r.capture(self.prefix, tail=self.tail)

    def test_missing_prior_permission_cannot_be_reconstructed_from_latest(self):
        latest = [r.current_view(head + tail) for head, tail in self.saved.values()]
        self.assertEqual(latest[0], latest[1])
        self.assertIsNone(r.cold(latest[0]))
        for allow, (head, tail) in self.saved.items():
            pin, blob = r.capture(head, tail=tail)
            state = r.recover(pin, blob, head, tail)
            self.assertEqual(state['kite'], [2, 'maker', allow])
            self.assertEqual(state['wind-2'], [1, 'helper', True])
            state['kite'][2] = not allow
            self.assertIs(r.recover(pin, blob, head, tail)['kite'][2], allow)

    def test_no_host_context_or_cut_coercion(self):
        for cut in (True, 3.0, 2, 4, 0, 51):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                r.recover(self.pin._replace(cut=cut), self.blob, self.prefix, self.tail)
        for index in range(3):
            context = list(r.CONTEXT)
            context[index] += '-other'
            changed = tuple(context)
            for pin in (self.pin, self.pin._replace(context=changed)):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    r.recover(pin, self.blob, self.prefix, self.tail, context=changed)
        for value in (b'', bytes(32), bytearray(self.pin.binding)):
            with self.assertRaises(ValueError):
                r.recover(self.pin._replace(binding=value), self.blob, self.prefix, self.tail)

    def test_host_commitment_disallows_mixed_and_stale_material(self):
        other, tail = self.saved[False]
        other_pin, other_blob = r.capture(other, tail=tail)
        for pin, blob, head, suffix in product((self.pin, other_pin), (self.blob, other_blob),
                                               (self.prefix, other), (self.tail, ())):
            if suffix and ((pin == self.pin) == (blob == self.blob) == (head == self.prefix)):
                continue
            with self.assertRaises(ValueError):
                r.recover(pin, blob, head, suffix)
        log = self.prefix + self.tail
        pinned = r.log_binding(r.CONTEXT, log)
        self.assertEqual(r.pinned_replay(pinned, log), r.reference(log))
        for changed in (other + tail, log[:-1], log[:-1] + (log[-1]._replace(text='改动'),)):
            with self.assertRaises(ValueError):
                r.pinned_replay(pinned, changed)
        with self.assertRaises(ValueError):
            r.pinned_replay(pinned, log, ('elsewhere', *r.CONTEXT[1:]))

    def test_reject_bad_shape_even_if_writer_pins_malformed_bytes(self):
        for candidate in (b'', b'[]', b'{}', b' ' + self.blob, self.blob * 2,
                          b'[' * 2000 + b']' * 2000, b' ' * (r.MAX_SNAPSHOT + 1),
                          b'{"a":[3,"s",true],"a":[3,"s",true]}',
                          r.encode({'kite': [True, 'maker', True]}),
                          r.encode({'kite': [3, 'maker', 1]}),
                          r.encode({'kite': [3, '', True]}),
                          r.encode({'kite': [2, 'maker', True]})):
            pin = self.pin._replace(binding=r.binding(r.CONTEXT, self.pin.cut, candidate,
                                                     self.prefix, self.tail))
            with self.subTest(size=len(candidate)), self.assertRaises(ValueError):
                r.recover(pin, candidate, self.prefix, self.tail)

    def test_bad_replies_never_release_a_revision_free_view(self):
        a = r.Message(1, 'a', 1, 'p', '风')
        b = r.Message(2, 'b', 1, 'q', '雨')
        for link in (('b', 1), ('a', 2), ('missing', 1), ('a', True), ['a', 1]):
            for operation in (r.latest_only, r.cold, r.replay):
                with self.subTest(link=link, operation=operation), self.assertRaises(ValueError):
                    operation((a, b._replace(reply=link)))
        with self.assertRaises(ValueError):
            r.cold((a._replace(reply=('b', 1)), b))
        self.assertEqual(r.cold((a, b._replace(reply=('a', 1)))), r.reference((a, b)))

    def test_valid_reply_may_refer_to_superseded_version(self):
        for order in product('ab', repeat=5):
            for link_bits in product((False, True), repeat=4):
                versions = {'a': 0, 'b': 0}
                rows = []
                for seq, (key, link) in enumerate(zip(order, (False, *link_bits)), 1):
                    versions[key] += 1
                    peer = 'b' if key == 'a' else 'a'
                    reply = (peer, versions[peer]) if link and versions[peer] else None
                    rows.append(r.Message(seq, key, versions[key], key, '云', reply=reply))
                history = tuple(rows)
                self.assertEqual(r.latest_only(r.current_view(history)), r.replay(history))

    def test_boundaries_and_invalid_tail_never_bypass_projection(self):
        msg, = self.tail
        for bad in (msg._replace(seq=4.0), msg._replace(seq=5), msg._replace(version=2),
                    msg._replace(key='kite', version=3), msg._replace(permitted=1),
                    msg._replace(reply=('kite', 1)), msg._replace(text='🪁' * 65),
                    msg._replace(key='风' * 11), msg._replace(speaker='')):
            with self.subTest(key=bad.key), self.assertRaises(ValueError):
                r.capture(self.prefix, tail=(bad,))
        rows = tuple(r.Message(seq, 'a', seq, '风', '🪁' * 64, seq != 46)
                     for seq in range(1, 52))
        pin, data = r.capture(rows[:46], tail=rows[46:50])
        self.assertEqual(r.recover(pin, data, rows[:46], rows[46:50]), {'a': [50, '风', False]})
        for head, tail in (((), ()), (rows[:45], rows[45:50]), (rows[:50], rows[50:])):
            with self.assertRaises(ValueError):
                r.capture(head, tail=tail)

    def test_offline_recount(self):
        archive = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3/RECOVERY78-results.json'
        saved = json.loads(archive.read_text(encoding='utf-8'))
        self.assertEqual(saved['script_sha256'], sha256(Path(r.__file__).read_bytes()).hexdigest())
        self.assertEqual(saved['cases_sha256'], sha256(r.encode(tuple(r.cases()))).hexdigest())
        self.assertEqual(saved['comparison'], r.compare())
        self.assertEqual(saved['exhaustive'], r.exhaust())
        self.assertEqual(saved['ablations'], r.ablations())
        self.assertEqual(saved['comparison']['matches'], 36)
        self.assertEqual(saved['exhaustive'], dict(traces=1024, checks=5120, matches=5120))
        self.assertEqual(saved['ablations']['accepted']['all'], [])
        for arm in saved['benchmark'].values():
            self.assertEqual(arm['calls'], 2400)
            self.assertEqual(sum(x['calls'] for x in arm['by_length'].values()), 2400)
            for entry in (arm, *arm['by_length'].values()):
                for clock in ('cpu', 'wall'):
                    self.assertEqual(entry[clock]['us'], sorted(entry[clock]['us']))
                    self.assertGreater(entry[clock]['per_second'], 0)
