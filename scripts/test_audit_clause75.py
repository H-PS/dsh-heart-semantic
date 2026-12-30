"""Frozen control checks and scoring unit tests. No experimental inference."""
from copy import deepcopy
from unittest import TestCase

from scripts import audit_clause75 as a


class Protocol(TestCase):
    def test_grid(self):
        pairs = a.controls()
        self.assertEqual(len(pairs), 24)
        streams = [c[k] for c in pairs.values() for k in a.LABELS]
        self.assertEqual(sum(map(len, streams)), 276)
        self.assertEqual(sum(r["speaker"] == "user" for rows in streams for r in rows), 148)
        self.assertEqual([len(r) for r in streams if len(r) >= 20], [20, 20, 50, 50])
        for c in pairs.values():
            for label in a.LABELS:
                visible = [r for r in a.projection(c[label]) if r]
                self.assertEqual(sum(list(a.key(r)) == c["target"] for r in visible), 1)

    def test_local_and_cross_links(self):
        case = dict(word="拿", target=["b", 1], restricted=a.expand([
            ["a", 1, "user", "噢。"], ["b", 1, "user", "✨🌠我拿了钥匙。"], ["c", 1, "user", "好。"]]))
        view = dict(links=[dict(origin=[1, 3, 4], content=[1, 4, 5]),
                           dict(origin=[0, 0, 1], content=[1, 0, 5])], life=[], decisions=[[[1, 4, 5], False, []]],
                    personal_evidence=[], materials={})
        result = a.endpoint(case, "restricted", view)
        self.assertTrue(result["cross"] and result["local"] and result["selected"] and result["covered"])
        view["links"][0]["content"] = [1, 3, 4]
        self.assertFalse(a.endpoint(case, "restricted", view)["local"])
        view["links"][1]["origin"] = None
        self.assertFalse(a.endpoint(case, "restricted", view)["cross"])

    def test_no_pair_credit_for_diagnostic_miss_or_lost_control(self):
        pair = dict(group="g")
        allow = dict.fromkeys(a.FIELDS, True)
        reject = dict(allow, life=False)
        scores = dict(restricted=dict(qualified=allow, clausal=reject), allowed=dict(qualified=allow, clausal=allow))

        def count(data):
            return a.summarize({"n": pair}, {"n": data})["g"]["matched"]["life"]

        self.assertEqual(count(scores), dict(qualified=0, clausal=1, added=["n"], removed=[]))
        missing = deepcopy(scores)
        for p in a.VERSIONS:
            missing["restricted"][p]["eligible"] = False
        self.assertEqual(count(missing)["clausal"], 0)
        loss = deepcopy(scores)
        loss["allowed"]["clausal"] = reject
        self.assertEqual(count(loss)["clausal"], 0)
