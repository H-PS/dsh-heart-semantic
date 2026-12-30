from copy import deepcopy
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.dreaming import DreamSession


EVENTS = [
    dict(id="e_walk", version=1, actor="owner", subject="公园", predicate="散步",
         at_utc=100, polarity="positive", factuality="asserted", state="active"),
    dict(id="e_cafe", version=1, actor="owner", subject="咖啡馆", predicate="喝咖啡",
         at_utc=200, polarity="positive", factuality="asserted", state="active"),
    dict(id="e_sea", version=1, actor="owner", subject="海边", predicate="看海",
         at_utc=300, polarity="positive", factuality="asserted", state="active"),
]


def request(identifier, kind, sources, subject, at_utc, polarity="positive"):
    return dict(id=identifier, kind=kind, sources=sources, subject=subject,
                at_utc=at_utc, polarity=polarity)


class DreamingTests(TestCase):
    def setUp(self):
        self.session = DreamSession(scope="private", actor="owner")

    def test_candidates_are_hypothetical_and_reality_is_not_written(self):
        original = deepcopy(EVENTS)
        packet = self.session.project(EVENTS, [
            request("r1", "counterfactual", ["e_walk"], "公园", 100, "negated"),
            request("r2", "alternate_subject", ["e_walk"], "咖啡馆", 100),
            request("r3", "alternate_time", ["e_walk"], "公园", 200),
            request("r4", "recombination", ["e_walk", "e_cafe"], "公园", 200),
            request("r5", "reflection", ["e_walk"], "公园", 100),
            request("r6", "association", ["e_walk", "e_cafe"], "公园", 200),
        ], now_utc=400)
        self.assertEqual(EVENTS, original)
        self.assertEqual(packet["reality"]["write_count"], 0)
        self.assertFalse(packet["persistent"])
        self.assertFalse(packet["memory_eligible"])
        self.assertEqual(len(packet["candidates"]), 6)
        self.assertTrue(all(item["factuality"] == "hypothetical" for item in packet["candidates"]))
        self.assertTrue(all(item["origin"] == "dreaming.candidate" for item in packet["candidates"]))
        self.assertTrue(all(not item["reality_write"] for item in packet["candidates"]))
        by_kind = {item["kind"]: item for item in packet["candidates"]}
        self.assertEqual(by_kind["counterfactual"]["polarity"], "negated")
        self.assertEqual(by_kind["alternate_subject"]["subject"], "咖啡馆")
        self.assertEqual(by_kind["alternate_time"]["at_utc"], 200)
        with self.assertRaises(TypeError):
            packet["candidates"].append({})

    def test_projection_is_deterministic_and_does_not_mix_candidates_into_sources(self):
        requests = [request("r", "counterfactual", ["e_walk"], "公园", 100, "negated")]
        first = self.session.project(EVENTS, requests, now_utc=400)
        second = self.session.project(EVENTS, requests, now_utc=400)
        self.assertEqual(first, second)
        self.assertEqual(first["reality"]["source_count"], 3)
        self.assertNotIn("r", first["reality"])
        self.assertNotIn(first["candidates"][0]["id"], first["reality"])

    def test_only_asserted_active_same_actor_sources_can_branch(self):
        for change in (
            {"e_walk": {"factuality": "reported"}},
            {"e_walk": {"state": "withdrawn"}},
            {"e_walk": {"at_utc": 401}},
            {"e_walk": {"actor": "other"}},
        ):
            events = deepcopy(EVENTS)
            events[0].update(change["e_walk"])
            with self.subTest(change=change), self.assertRaises(ContractError):
                self.session.project(events, [request("r", "counterfactual", ["e_walk"], "公园", 100, "negated")], now_utc=400)

    def test_unknown_person_time_and_cross_actor_recombination_are_rejected(self):
        cases = (
            request("r1", "alternate_subject", ["e_walk"], "陌生人", 100),
            request("r2", "alternate_time", ["e_walk"], "公园", 999),
            request("r3", "recombination", ["e_walk", "e_cafe"], "公园", 200, "negated"),
        )
        for item in cases:
            with self.subTest(item=item), self.assertRaises(ContractError):
                self.session.project(EVENTS, [item], now_utc=400)

    def test_future_request_source_and_budget_are_rejected(self):
        with self.assertRaises(ContractError):
            self.session.project(EVENTS, [request("r", "counterfactual", ["missing"], "公园", 100, "negated")], now_utc=400)
        with self.assertRaises(ContractError):
            self.session.project(EVENTS, [request("r", "counterfactual", ["e_walk"], "公园", 200, "negated")], now_utc=400)
        with self.assertRaises(ContractError):
            self.session.project(EVENTS, [request("r", "counterfactual", ["e_walk"], "公园", 100, "negated")] * 33, now_utc=400)
        with self.assertRaises(ContractError):
            self.session.project(EVENTS, [request("r", "recombination", ["e_walk", "e_walk"], "公园", 100)], now_utc=400)


class DreamLineageTests(TestCase):
    def project(self, events=EVENTS, *, scope="private", actor="owner"):
        return DreamSession(scope=scope, actor=actor).project(events, [
            request("person", "alternate_subject", ["e_walk"], "咖啡馆", 100),
            request("time", "alternate_time", ["e_walk"], "公园", 200),
            request("base", "reflection", ["e_walk"], "公园", 100),
        ], now_utc=400)["candidates"]

    def test_support_revision_changes_only_dependent_identities(self):
        changed = deepcopy(EVENTS)
        changed[1]["version"] += 1
        before, after = self.project(), self.project(changed)
        self.assertEqual([a["id"] != b["id"] for a, b in zip(before, after)], [True, True, False])
        self.assertEqual([item["supports"] for item in after], [[["e_cafe", 2]], [["e_cafe", 2]], []])
        for item in after:
            self.assertEqual(item["sources"], [["e_walk", 1]])
            self.assertEqual(item["predicate"], ["散步"])
        changed[2]["version"] += 1
        self.assertEqual(after, self.project(changed))

    def test_binding_changes_every_id(self):
        initial = self.project()
        for projection in (self.project(scope="different"),
                           self.project([dict(e, actor="other") for e in EVENTS], actor="other")):
            self.assertTrue(all(a["id"] != b["id"] for a, b in zip(initial, projection)))

    def test_support_order_independence_and_last_withdrawal(self):
        initial = self.project()
        extended = EVENTS + [dict(EVENTS[1], id="another", version=7, predicate="经过")]
        multiple = self.project(extended)
        self.assertEqual(multiple, self.project(extended[::-1]))
        for item in multiple[:2]:
            self.assertEqual(item["supports"], [["another", 7], ["e_cafe", 1]])
            with self.assertRaises(TypeError):
                item["supports"][0][1] = 0
        self.assertEqual(initial, self.project(EVENTS + [dict(extended[-1], state="withdrawn")]))
        extended = deepcopy(extended)
        extended[1]["state"] = "withdrawn"
        surviving = self.project(extended)
        self.assertEqual(surviving[0]["supports"], [["another", 7]])
        self.assertNotEqual(multiple[0]["id"], surviving[0]["id"])
        extended[-1]["state"] = "withdrawn"
        with self.assertRaises(ContractError):
            self.project(extended)

    def test_separate_person_and_time_support_with_negated_source(self):
        events = [dict(EVENTS[0], subject="甲", polarity="negated"),
                  dict(EVENTS[1], subject="乙"), dict(EVENTS[2], subject="丙")]
        items = DreamSession(scope="private", actor="owner").project(events, [
            request("p", "alternate_subject", ["e_walk"], "乙", 100, "negated"),
            request("t", "alternate_time", ["e_walk"], "甲", 300, "negated"),
            request("n", "counterfactual", ["e_walk"], "甲", 100, "positive"),
        ], now_utc=400)["candidates"]
        self.assertEqual([i["supports"] for i in items], [[["e_cafe", 1]], [["e_sea", 1]], []])
        self.assertEqual([i["polarity"] for i in items], ["negated", "negated", "positive"])

    def test_full_budget_with_shared_support_and_duplicate_events(self):
        rows = [dict(EVENTS[0], id=f"m{i}", subject="甲", at_utc=i) for i in range(64)]
        rows.extend(dict(EVENTS[1], id=f"a{i}", subject="乙") for i in range(64))
        requests = [request(f"r{i}", "alternate_subject", [f"m{i}"], "乙", i) for i in range(64)]
        session = DreamSession(scope="test", actor="owner", max_candidates=64)
        initial = session.project(rows, requests, now_utc=400)["candidates"]
        self.assertEqual(initial, session.project(rows[::-1], requests, now_utc=400)["candidates"])
        self.assertEqual(len({c["id"] for c in initial}), 64)
        expected = sorted([[f"a{i}", 1] for i in range(64)])
        self.assertTrue(all(c["supports"] == expected and not c["reality_write"] for c in initial))
        for version in (1, 2):
            with self.assertRaisesRegex(ContractError, "duplicate reality event"):
                session.project(rows[:-1] + [dict(rows[-2], version=version)], requests, now_utc=400)
        with self.assertRaisesRegex(ContractError, "duplicate dream candidate"):
            session.project(rows, [requests[0], dict(requests[0], id="duplicate")], now_utc=400)

