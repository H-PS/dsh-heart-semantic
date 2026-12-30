from copy import deepcopy
import json
from unittest import TestCase

from scripts import probe_revision40 as probe


class ProbeTests(TestCase):
    def test_frozen_suite_identity_and_denominators(self):
        reference = json.loads(probe.REFERENCE.read_text())
        suite = probe.cases()
        for case in suite:
            probe.validate(case)
        self.assertEqual(probe.fingerprint(suite), reference['suite_sha256'])
        self.assertEqual(reference['total']['turns'], sum(len(case.turns) for case in suite))
        for field in ('suite_sha256', 'script_sha256', 'groups', 'total'):
            changed = deepcopy(reference)
            if field == 'groups':
                changed[field]['extra'] = {}
            elif field == 'total':
                changed[field]['protected'] -= 1
            else:
                changed[field] = 'different'
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.compare(changed, reference)

    def test_exact_utf16_anchors_and_revision_trace(self):
        sentence = '🎞️我拍了浪花，口误，我拍了烟花。'
        case = probe.Case('inline', probe.talk(sentence), probe.Claim(0, '拍', '浪花'),
                          probe.Claim(0, '拍', '烟花', 1))
        pred, value = probe.anchors(case, case.old)
        self.assertEqual(pred, (0, 4, 5))
        new_pred, new_value = probe.anchors(case, case.new)
        old = dict(predicate=pred, arguments=[dict(role='theme', span=value)], retracted=True,
                   memory_eligible=False, factuality='not_asserted', revision_provenance=dict(
                       type='correction', confirmed=True, span=probe.locate(case, 0, '口误'),
                       target=dict(original=value)))
        new = dict(predicate=new_pred, arguments=[dict(role='theme', span=new_value)],
                   memory_eligible=True, unresolved=False, status='asserted', factuality='asserted')
        result = dict(events=[old, new], consumer_views=dict(life=dict(events=[new])))
        self.assertEqual(probe.score(case, result)['pair'], 1)
        old['revision_provenance']['target']['original'] = new_value
        self.assertEqual(probe.score(case, result)['pair'], 0)
        result['consumer_views']['life']['events'].append(old)
        self.assertEqual(probe.score(case, result)['old_life'], 1)

    def test_no_score_on_degraded_route(self):
        with self.assertRaises(RuntimeError):
            probe.check_engine(dict(provenance=dict(route=probe.ROUTE), diagnostics=dict(
                route=probe.ROUTE, selected='candidate', stages={'joint': 'RUN'})))
