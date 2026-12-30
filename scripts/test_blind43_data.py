"""No engines or score-dependent annotations in this test."""
from hashlib import sha256
from unittest import TestCase

from scripts import blind43_data as data


class Annotations(TestCase):
    def test_utf16_emoji_and_repeated_mention(self):
        row = data.parse('E self +你说谁？|🚌我想了想，[我]确实{担忧}。', 'demo')
        self.assertEqual(row['turns'], [dict(speaker='guest', text='你说谁？'),
                                        dict(speaker='user', text='🚌我想了想，我确实担忧。')])
        self.assertEqual(data.anchor(row['turns'], row['subject']), (1, 7, 8))
        self.assertEqual(data.anchor(row['turns'], row['predicate']), (1, 10, 12))
        self.assertEqual(row['subject'], [1, '我', 1])
        self.assertTrue(row['emotion'])

    def test_ellipsis(self):
        row = data.parse('A other [某甲]呢？|+刚{走}。', 'demo')
        self.assertTrue(row['history'])
        self.assertFalse(row['life'])
        self.assertFalse(row['emotion'])

    def test_malformed_annotation(self):
        for script in ('[我]{做}了。|继续。', '我{拿}到。', '[我]说[我]{做}。', '[我]{做。', '[我]{拿|走}了。',
                       '{唱}的是[我]。', '+[我]{写}。', '[他]{写}。', '[我{哭}]。', '+|[我]{哭}。'):
            with self.subTest(script=script), self.assertRaises(ValueError):
                data.parse('A self ' + script, 'demo')

    def test_population(self):
        self.assertEqual(sha256(data.DATA.read_bytes()).hexdigest(),
                         'a2a2cff755eca6f817715cad756d5445f168e50c29fae69682dbb35b89775d2e')
        rows = data.load()
        counts = data.inventory(rows)
        self.assertEqual((counts['scenes'], counts['turns'], counts['history']), (100, 274, 12))
        self.assertEqual(counts['long'], [20, 25, 40, 50])
        self.assertEqual(data.overlap(rows), dict(reference_texts=768, max_within=.083333,
                                                   max_against_prior=.133333))
