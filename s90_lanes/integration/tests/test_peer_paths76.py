"""Compare the linear journal walk to direct recursion on small reply forests."""
from itertools import product
from unittest import TestCase

from s90_lanes.integration.peer_journal import _branch


def ancestry(parents, controls, end):
    if end < 0:
        return []
    parent = parents[end]
    if parent is None:
        return ancestry(parents, controls, end - 1) + [end]
    if any(controls[parent + 1:end]):
        return []
    prefix = ancestry(parents, controls, parent)
    return prefix + [end] if prefix else []


class Forest(TestCase):
    def test_five_message_forests(self):
        variants = [(None, *range(index)) for index in range(5)]
        for parents in product(*variants):
            for controls in product((False, True), repeat=5):
                rows = []
                for index, parent in enumerate(parents):
                    row = dict(id=str(index), version=1, speaker='A',
                               text='收回上一句。' if controls[index] else '嗯。')
                    if parent is not None:
                        row['reply_to'] = (str(parent), 1)
                    rows.append(row)
                self.assertEqual(_branch(rows), ancestry(parents, controls, 4), (parents, controls))
