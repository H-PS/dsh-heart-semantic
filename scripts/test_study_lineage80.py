"""Behavior and denominator checks for the archived, offline branch experiment."""
from itertools import product
import unittest

from scripts import study_lineage80 as probe


def message(key, text, *, parent=None, grant=True):
    row = dict(id=key, version=1, text=text, allow_context=grant)
    if parent is not None:
        row["reply_to"] = [parent, 1]
    return row


def observations(*decisions, links=()):
    return dict(decisions=decisions, links=links, arguments=[[] for _ in decisions])


class Lineage(unittest.TestCase):
    def test_bounded_earlier_parents(self):
        for parents in ((None, True), (None, 1), (2, None), (-1,), (None,) * 257):
            with self.assertRaises(ValueError):
                probe.Branches(parents, ("support",) * len(parents))

    def test_paths_match_independent_reverse_walk(self):
        for n in range(1, 5):
            nodes = [tuple([None, *range(i)]) for i in range(n)]
            for parents in product(*nodes):
                for states in product(("block", "neutral", "support"), repeat=n):
                    graph = probe.Branches(parents, states)
                    expected = []
                    for pos in range(n):
                        p = parents[pos]
                        while p is not None:
                            if states[p] == "block" or (states[p] == "neutral" and parents[p] is None):
                                break
                            p = parents[p]
                        expected.append(p is None)
                    self.assertEqual(tuple(expected), graph.allows("relay"))

    def test_branch_isolation_and_neutral_root(self):
        graph = probe.Branches((None, None, 0, 1, 2, 3),
                               ("neutral", "support", "neutral", "neutral", "support", "support"))
        self.assertEqual(graph.allows("relay"), (True, True, False, True, False, True))
        self.assertTrue(graph.allows("one_hop")[4])
        self.assertFalse(graph.allows("strict")[5])

    def test_neutral_requires_context_and_anchored_whole_text(self):
        root = message("root", "我到了车站。")
        claims = observations(([0, 1, 2], True, []), ([1, 0, 1], False, ["unconfirmed_claim"]))
        for text, grant, state in (("嗯。", True, "neutral"), ("好！", True, "neutral"),
                                   ("好？", True, "block"), ("嗯。", False, "block"),
                                   ("好。听说。", True, "block"), ("哦。也许", True, "block")):
            rows = [root, message("via", text, parent="root", grant=grant)]
            self.assertEqual(probe.classify(rows, claims).states, ("support", state))
        rows = [root, message("via", "好。", parent="root")]
        claims["links"] = [dict(content=[1, 0, 1])]
        self.assertEqual(probe.classify(rows, claims).states[1], "block")
        claims["links"] = []
        claims["decisions"][1][2].append("restricted_reply")
        self.assertEqual(probe.classify(rows, claims).states[1], "block")

    def test_mixed_and_missing_reviews_never_supply_witness(self):
        rows = [message("root", "我去了公园。也许会再去。"), message("other", "随口一说。")]
        claims = observations(([0, 1, 2], True, []), ([0, 11, 12], False, ["unconfirmed_claim"]))
        self.assertEqual(probe.classify(rows, claims).states, ("block", "block"))

    def test_own_predicate_cannot_launder_a_role_on_blocked_branch(self):
        claims = observations(([2, 2, 3], True, []))
        claims["arguments"][0].append(("theme", [1, 2, 4]))
        graph = probe.Branches((None, 0, None), ("block", "support", "support"))
        self.assertEqual(probe.keep(claims, graph.allows("relay")), set())
        self.assertEqual(probe.keep(claims, graph.allows("local")), {(2, 2, 3)})

    def test_unbound_or_malformed_parent(self):
        root, child = message("root", "我到了车站。"), message("child", "好。", parent="root")
        for reference in (["root", True], ["root", 2], ["missing", 1]):
            with self.assertRaises(ValueError):
                probe.classify([root, dict(child, reply_to=reference)], observations())
        with self.assertRaises(ValueError):
            probe.classify([None, child], observations())

    def test_reproduce_retired_cases(self):
        result, graphs = probe.score(probe.ARMS)
        self.assertEqual({k: len(v) for k, v in graphs.items()}, {"ANCESTOR79": 173, "RESTORE77": 93})
        for k, counts in (("ANCESTOR79/allow", (18, 18, 15, 18)), ("ANCESTOR79/block", (14, 3, 0, 0)),
                          ("RESTORE77/allowed", (10,) * 4), ("RESTORE77/restricted", (0,) * 4)):
            for field in ("personal_evidence", "life"):
                self.assertEqual(result["summary"][k][field], dict(zip(probe.ARMS, counts, strict=True)))


if __name__ == "__main__":
    unittest.main()
