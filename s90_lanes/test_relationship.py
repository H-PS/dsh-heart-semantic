"""Relationship contract tests, not a language classification benchmark."""
from copy import deepcopy
import json
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.affect import PasSession
from s90_lanes.relationship import RelationshipBook


def book(**changes):
    params = dict(channel="offline", room="garden", visibility="private", agent="voice", audience="user")
    return RelationshipBook(**dict(params, **changes))


def receipt(seq, action, **values):
    base = dict(seq=seq, scope=book().scope, action=action, agent="voice", audience="user", at_utc=seq)
    return dict(base, **values)


def source(seq, **changes):
    values = dict(id=str(seq), version=1, basis="direct_relation", claim="neighbour", speaker="user",
                  episode=str(seq), share="private", text="🔔住在同楼。", start=2, end=6, expires_utc=40)
    return receipt(seq, "source", **dict(values, **changes))


def approve(seq, *refs, **changes):
    return receipt(seq, "confirm", **dict(dict(supports=list(refs), expires_utc=50), **changes))


def load(*events, **config):
    live = book(**config)
    for event in events:
        live.append(event, now_utc=event["at_utc"])
    return live


class TestRelationship(TestCase):
    def test_read_only_exact_excerpt_and_immutable_receipts(self):
        rows = [source(1), approve(2, 1)]
        original = deepcopy(rows)
        live = load(*rows)
        rows[0]["text"] = "变更"
        rows[1]["supports"].clear()
        for event in original:
            self.assertFalse(live.append(event, now_utc=3))
        result = live.view(now_utc=3)
        self.assertEqual(result["sources"][0]["span_utf16"], [2, 6])
        self.assertEqual(result["confirmed"], dict(seq=2, kind="confirmed_relation", text="住在同楼",
                                                 expires_utc=40, claim="neighbour", supports=[1]))
        with self.assertRaises(TypeError):
            result["confirmed"]["supports"].clear()
        self.assertEqual(load(*original).view(now_utc=3), result)

    def test_non_durable_never_upgrades_even_when_repeated(self):
        for basis in ("temporary_address", "inference", "reported"):
            live = load(source(1, basis=basis), source(2, basis=basis))
            with self.assertRaises(ContractError):
                live.append(approve(3, 1, 2), now_utc=3)
            self.assertNotIn("同楼", json.dumps(live.view(now_utc=3), ensure_ascii=False))
            self.assertEqual(live.host_profiles(now_utc=3), [])

    def test_habit_requires_independent_matching_evidence_and_review(self):
        first = source(1, basis="habit_observation", claim="weekly")
        second = source(2, basis="habit_observation", claim="weekly")
        for other in (dict(second, episode="1"), dict(second, claim="daily"),
                      dict(second, share="none"), dict(second, basis="direct_relation")):
            with self.assertRaises(ContractError):
                load(first, other, approve(3, 1, 2))
        live = load(first, second)
        self.assertIsNone(live.view(now_utc=2)["confirmed"])
        for refs in ([], [1], [1, 1], [2, 1], [1, True], [1, 3]):
            with self.assertRaises(ContractError):
                live.append(approve(3, *refs), now_utc=3)
        live.append(approve(3, 1, 2), now_utc=3)
        self.assertEqual(live.view(now_utc=3)["confirmed"]["kind"], "stable_habit")
        live.append(receipt(4, "withdraw", id="1", version=2), now_utc=4)
        self.assertIsNone(live.view(now_utc=4)["confirmed"])
        self.assertTrue(live.host_profiles(now_utc=4)[-1]["withdrawn"])

    def test_scope_is_terminal_and_group_sharing_explicit(self):
        for changes in (dict(channel="elsewhere"), dict(room="other"), dict(visibility="group"),
                        dict(audience="peer"), dict(agent="clone")):
            with self.assertRaises(ContractError):
                load(source(1), **changes)
        group = book(visibility="group")
        with self.assertRaises(ContractError):
            group.append(source(1, scope=group.scope), now_utc=1)
        group.append(source(1, scope=group.scope, share="group"), now_utc=1)
        with self.assertRaises(ContractError):
            group.append(approve(2, 1), now_utc=2)
        group.append(approve(2, 1, scope=group.scope), now_utc=2)
        self.assertIsNotNone(group.view(now_utc=2)["confirmed"])
        with self.assertRaises(ContractError):
            load(source(1, share="none"), approve(2, 1))

    def test_version_and_deadline_are_not_reinterpreted(self):
        live = load(source(1), approve(2, 1), source(3, id="1", version=2))
        self.assertIsNone(live.view(now_utc=3)["confirmed"])
        with self.assertRaises(ContractError):
            live.append(approve(4, 1), now_utc=4)
        live.append(approve(4, 3, expires_utc=7), now_utc=4)
        self.assertEqual(live.view(now_utc=6)["confirmed"]["supports"], [3])
        self.assertIsNone(live.view(now_utc=7)["confirmed"])
        with self.assertRaises(ContractError):
            live.view(now_utc=6)
        with self.assertRaises(ContractError):
            load(source(1, expires_utc=2), approve(2, 1))

    def test_revoke_replacement_and_unrelated_change_never_restore(self):
        live = load(source(1), approve(2, 1), source(3), approve(4, 3), receipt(5, "withdraw", id="1", version=2))
        self.assertEqual(live.view(now_utc=5)["confirmed"]["seq"], 4)
        for invalid in (approve(6, 3), receipt(6, "revoke", review=2), approve(6, 4)):
            with self.assertRaises(ContractError):
                live.append(invalid, now_utc=6)
        live.append(receipt(6, "revoke", review=4), now_utc=6)
        self.assertFalse(live.append(approve(2, 1), now_utc=7))
        self.assertIsNone(live.view(now_utc=7)["confirmed"])
        for invalid in (approve(7, 3), source(7, id="1", version=3)):
            with self.assertRaises(ContractError):
                live.append(invalid, now_utc=7)

    def test_invalid_positions_shapes_and_redelivery(self):
        live = load(source(1), approve(2, 1))
        for invalid in (source(1, version=True), source(1, episode="different"), approve(2, True),
                        source(3, start=1), source(3, speaker="peer"), source(3, end=2),
                        source(3, at_utc=1), source(3, at_utc=4), source(3, extra=True),
                        source(3, version=2), source(4), receipt(3, "withdraw", id="unknown", version=1)):
            with self.assertRaises(ContractError):
                live.append(invalid, now_utc=3)
        self.assertEqual(live.view(now_utc=3)["position"], 2)

    def test_pas_consumer_uses_only_current_approved_text(self):
        live = book()
        pas = PasSession(scope=live.scope, self_speaker="user", agent="voice", zone="UTC",
                         tokenizer="test-codepoints", count_tokens=len, budget_tokens=512)
        messages = []
        for seq, row in enumerate([source(1), approve(2, 1), receipt(3, "withdraw", id="1", version=2)], 1):
            live.append(row, now_utc=seq)
            messages.append(dict(scope=live.scope, speaker="user", id=str(seq), version=1, text="今天呢？"))
            packet = pas.begin(messages, profiles=live.host_profiles(now_utc=seq), activities=[], now_utc=seq)["pas"]
            request = json.loads(packet["packet"]["request_json"])
            self.assertEqual(request["context"], [{"relationship": "住在同楼"}] if seq == 2 else [])
            self.assertEqual(request["messages"][0]["content"], "今天呢？")
            self.assertEqual(packet["used_utf16"], 4 if seq == 2 else 0)

    def test_capacity_exhaustion_closes_both_outputs(self):
        for terminal in (receipt(257, "withdraw", id="1", version=2), receipt(257, "revoke", review=2)):
            live = load(source(1, expires_utc=900), approve(2, 1, expires_utc=800))
            for position in range(3, 257):
                live.append(source(position, share="none", expires_utc=300), now_utc=position)
            self.assertIsNotNone(live.view(now_utc=256)["confirmed"])
            with self.assertRaises(ContractError):
                live.append(terminal, now_utc=257)
            self.assertIsNone(live.view(now_utc=257)["confirmed"])
            self.assertEqual(live.view(now_utc=257)["status"], "blocked")
            self.assertTrue(live.host_profiles(now_utc=257)[-1]["withdrawn"])
            with self.assertRaises(ContractError):
                live.append(terminal, now_utc=258)
            self.assertEqual(len(live.host_profiles(now_utc=258)), 2)

    def test_same_episode_cannot_vote_twice_or_restore_via_alias(self):
        first = source(1, basis="habit_observation")
        second = source(2, basis="habit_observation")
        duplicate = source(3, basis="habit_observation", episode="1")
        with self.assertRaises(ContractError):
            load(first, second, duplicate, approve(4, 1, 2, 3))
        live = load(source(1), source(2, episode="1"), approve(3, 2), receipt(4, "revoke", review=3))
        with self.assertRaises(ContractError):
            live.append(approve(5, 1), now_utc=5)
