"""Pinned shadow recovery, independent of generation, clocks and counter state."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, shadow
from s90_lanes.personality import PersonalitySession
from scripts.replay_personality98 import BINDING, decision, publication, session, step


def pin(blob):
    return sha256(blob).hexdigest()


class PersonalityRecovery(TestCase):
    def setUp(self):
        clock = patch.object(association, "monotonic", return_value=30)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.live = session()
        self.messages, self.rows, self.activities = [], [], []

    def send(self, row):
        return step(self.live, self.messages, self.rows, row)

    def resume(self, blob, **changes):
        options = dict(BINDING, messages=self.messages, activities=self.activities,
                       decisions=self.rows, through=len(self.rows), expected_sha256=pin(blob),
                       now_utc=self.rows[-1]["at_utc"], zone="UTC", tokenizer="test-codepoints",
                       count_tokens=len, budget_tokens=1024)
        return PersonalitySession.restore(blob, **(options | changes))

    def read(self, live, at):
        return live.begin(self.messages, decisions=self.rows, through=len(self.rows),
                          activities=self.activities, now_utc=at)

    def test_restore_every_boundary_and_continue_without_republishing(self):
        uninterrupted, other_messages, commands = session(), [], []
        for row in [decision(1, "review", tone="plain"), decision(2, length="brief"),
                    decision(3, occasion="work"), decision(4), decision(5, "revoke", review=1),
                    decision(6), decision(7, "retire")]:
            expected = step(uninterrupted, other_messages, commands, row)
            self.assertEqual(self.send(row), expected)
            blob = self.live.checkpoint()
            with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                self.live = self.resume(blob)
                self.assertEqual(self.live.checkpoint(), blob)
                self.assertIsNone(self.read(self.live, row["at_utc"]))
        with self.assertRaisesRegex(ContractError, "retired edition"):
            self.send(decision(8))

    def test_pinned_publication_excludes_live_chat_and_consumed_life(self):
        pub = publication()
        self.live = session(publication=pub)
        pub["styles"][0]["expression"] = "mutated"
        self.rows.append(decision(1))
        self.messages.append(dict(scope="local-room", speaker="reader", id="1", version=1,
                                  text="一段不能随快照保存的闲聊"))
        self.activities.append(dict(scope="local-room", audience="reader", agent="assistant",
                                    phase="completed", at_utc=1, id="event", version=1,
                                    life="看完了那本画册。", mood="稍感怀念", impact=0.8,
                                    allow_context=True, origin="life.experienced"))
        self.assertTrue(self.read(self.live, 1)["shadow"]["pas"]["living"])
        blob = self.live.checkpoint()
        state = json.loads(blob)
        self.assertEqual(state["publication"], publication())
        for phrase in ("mutated", self.messages[0]["text"], "画册", "怀念"):
            self.assertNotIn(phrase, json.dumps(state, ensure_ascii=False))
        with self.assertRaises(ContractError):
            self.resume(blob, activities=[])
        restored = self.resume(blob, count_tokens=lambda data: self.fail("recounted old request"))
        self.assertIsNone(self.read(restored, 1))
        restored = self.resume(blob)
        self.rows.append(decision(2))
        self.messages.append(dict(self.messages[0], id="2", text="接着说吧。"))
        actual = self.read(restored, 2)
        self.assertEqual(actual, self.read(self.live, 2))
        self.assertIsNone(actual["shadow"]["pas"]["living"])

    def test_old_checkpoint_cannot_replace_revocation(self):
        self.send(decision(1, "review", tone="plain"))
        old = self.live.checkpoint()
        self.send(decision(2, "revoke", review=1))
        latest = self.live.checkpoint()
        with self.assertRaises(ContractError):
            self.resume(old, expected_sha256=pin(latest), decisions=self.rows[:1], through=1)
        with self.assertRaises(ContractError):
            self.resume(latest, decisions=[decision(1, "review", tone="warm"), self.rows[1]])
        self.live = self.resume(latest)
        self.assertEqual(self.send(decision(3))["selected"]["tone"], "warm")

    def test_exact_binding_and_prefix_required(self):
        self.send(decision(1))
        blob = self.live.checkpoint()
        for override in [dict(edition="other"), dict(revision=4), dict(revision=True),
                         dict(agent="other"), dict(audience="other"), dict(scope="other"),
                         dict(zone="Asia/Tokyo"), dict(budget_tokens=50), dict(budget_utf16=1),
                         dict(tokenizer="other"), dict(decisions=[]), dict(through=True),
                         dict(through=0), dict(through=2), dict(decisions=[decision(1, seq_alias=1)]),
                         dict(messages=[dict(self.messages[0], text="改写")]), dict(messages=[]),
                         dict(now_utc=0), dict(now_utc=True), dict(expected_sha256=None)]:
            with self.subTest(override=override), self.assertRaises(ContractError):
                self.resume(blob, **override)
        self.clock.return_value = 29
        with self.assertRaises(ContractError):
            self.resume(blob)

    def test_clock_and_expiry_survive_two_restarts(self):
        self.send(decision(1, "review", length="brief", expires_utc=4))
        self.live = self.resume(self.live.checkpoint(), now_utc=4)
        blob = self.live.checkpoint()
        with self.assertRaises(ContractError):
            self.resume(blob, now_utc=3)
        self.live = self.resume(blob, now_utc=4)
        view = self.send(decision(2, at_utc=4))["selected"]
        self.assertEqual((view["length"], view["sources"]["length"]), ("normal", "edition"))

    def test_failed_reads_cannot_publish_a_stale_checkpoint(self):
        self.send(decision(1))
        with self.assertRaises(ContractError):
            self.live.begin(self.messages, decisions=self.rows + [decision(2, "retire")],
                            through=3, activities=[], now_utc=3)
        with self.assertRaises(ContractError):
            self.live.checkpoint()
        with self.assertRaises(ContractError):
            self.send(decision(2))
        with self.assertRaises(ContractError):
            self.live.checkpoint()

    def test_review_tail_still_pins_life_withdrawal(self):
        self.send(decision(1))
        self.rows.append(decision(2, "review", tone="plain"))
        base = dict(scope="local-room", audience="reader", agent="assistant", at_utc=2, id="activity")
        self.activities.extend([
            dict(base, version=1, phase="completed", origin="life.experienced", allow_context=True,
                 life="我刚整理了书架。", mood="感到轻松。", impact=0.5),
            dict(base, version=2, phase="withdrawn")])
        self.assertIsNone(self.read(self.live, 2))
        blob = self.live.checkpoint()
        with self.assertRaisesRegex(ContractError, "Life prefix"):
            self.resume(blob, activities=[])
        resumed = self.resume(blob)
        self.rows.append(decision(3))
        self.messages.append(dict(self.messages[0], id="3"))
        self.activities.pop()
        for reader in (self.live, resumed):
            with self.assertRaisesRegex(ContractError, "Life journal prefix"):
                self.read(reader, 3)

    def test_control_cannot_drop_conversation_withdrawal(self):
        self.send(decision(1))
        self.rows.append(decision(2, "review", tone="plain"))
        self.messages.append(dict(scope="local-room", speaker="reader", id="1", version=2, withdrawn=True))
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            self.assertIsNone(self.read(self.live, 2))
            blob = self.live.checkpoint()
            with self.assertRaises(ContractError):
                self.resume(blob, messages=self.messages[:1])
            resumed = self.resume(blob)
        self.rows.append(decision(3))
        self.messages.pop()
        self.messages.append(dict(self.messages[0], id="3"))
        for reader in (self.live, resumed):
            with self.assertRaisesRegex(ContractError, "changed conversation prefix"):
                self.read(reader, 3)

    def test_control_does_not_publish_pending_message(self):
        self.rows.append(decision(1, "review", tone="plain"))
        self.messages.append(dict(scope="local-room", speaker="reader", id="2", version=1, text="早上好"))
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            self.assertIsNone(self.read(self.live, 1))
            with self.assertRaisesRegex(ContractError, "uncommitted"):
                self.live.checkpoint()
        self.rows.append(decision(2))
        self.assertEqual(self.read(self.live, 2)["selected"]["tone"], "plain")
        self.assertIsNone(self.read(self.resume(self.live.checkpoint()), 2))

    def test_bad_or_missing_decision_cannot_unsee_withdrawal(self):
        for through in (1, 2):
            with self.subTest(through=through):
                live, rows, messages = session(), [], []
                step(live, messages, rows, decision(1))
                withdrawn = dict(scope="local-room", speaker="reader", id="1", version=2, withdrawn=True)
                with self.assertRaises(ContractError):
                    live.begin(messages + [withdrawn], decisions=rows, through=through,
                               now_utc=2, activities=[])
                with self.assertRaisesRegex(ContractError, "changed conversation prefix"):
                    step(live, messages, rows, decision(2))

    def test_reject_invalid_even_if_pinned(self):
        self.send(decision(1))
        blob = self.live.checkpoint()
        state = json.loads(blob)
        variants = [dict(state, extra=1), dict(state, schema="other"),
                    dict(state, publication=None), dict(state, through=True)]
        for raw in [blob + b" ", b"{", b"[]", b"null", b"\xff",
                    *(json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
                      for v in variants)]:
            with self.subTest(size=len(raw)), self.assertRaises(ContractError):
                self.resume(raw)

    def test_selected_receipt_requires_the_published_message_even_if_repinned(self):
        self.send(decision(1))
        state = json.loads(self.live.checkpoint())
        state["pas"].update(published=0, report=None)
        raw = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        with self.assertRaises(ContractError):
            self.resume(raw, messages=[])

    def test_repinned_unrelated_report_cannot_cover_a_selected_receipt(self):
        self.send(decision(1))
        state = json.loads(self.live.checkpoint())
        other, messages = session(), []
        step(other, messages, [], decision(1, id="unrelated"))
        state["pas"] = json.loads(other.checkpoint())["pas"]
        raw = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        with self.assertRaises(ContractError):
            self.resume(raw, messages=messages)
