"""Recovery of the same publication and host journals across monotonic epochs."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from s90_integrated.schema import ContractError
from s90_lanes import personality_epoch as recovery
from s90_lanes.integration import association, shadow
from s90_lanes.personality import _encode
from scripts.replay_personality98 import session, decision
from scripts.replay_personality_recovery import CONFIG, deliveries


class EpochRecovery(TestCase):
    def setUp(self):
        clock = patch.object(association, "monotonic", return_value=30)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def source(self, end=2, deadline=None, mode="keep"):
        stages = list(deliveries(8, mode, True))
        if deadline is not None:
            stages[1][0]["messages"][0]["expires_at"] = deadline
        live = session()
        for args, _ in stages[:end]:
            live.begin(**args)
        raw = live.checkpoint()
        self.pin = recovery.pin(raw, epoch=3)
        self.args = args
        self.follow = stages[end:]
        self.live = live
        return raw

    def resume(self, raw, target=4, **changes):
        params = dict(CONFIG, **self.args, read_head=lambda: (target, self.pin), source_epoch=3)
        return recovery.restore(raw, **(params | changes))

    def test_lower_clock_continues_without_replaying_life_or_losing_temporary_style(self):
        raw = self.source()
        args = self.follow[0][0]
        expected = self.live.begin(**args)
        self.clock.return_value = 2
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            restored = self.resume(raw)
            self.assertIsNone(restored.begin(**self.args))
        packet = restored.begin(**args)
        self.assertEqual(packet, expected)
        self.assertFalse(packet["shadow"]["pas"]["living"])
        self.assertEqual(packet["selected"]["sources"]["length"], "turn")
        self.assertEqual(packet["selected"]["sources"]["tone"], 1)
        self.assertEqual(recovery.pin(raw, epoch=3), self.pin)
        self.assertEqual(json.loads(json.loads(restored.checkpoint())["pas"]["report"])["watermark"], 2)

    def test_higher_clock_never_imports_a_finite_grant_even_outside_the_window(self):
        for deadline in (0, 30, 50, 1e15):
            self.clock.return_value = 30
            raw = self.source(end=8, deadline=deadline)
            self.clock.return_value = 32
            with self.subTest(deadline=deadline), self.assertRaisesRegex(ContractError, "deadline"):
                self.resume(raw)
            self.assertIsNone(self.resume(raw, target=3).begin(**self.args))

    def test_same_epoch_does_not_reset_the_old_watermark(self):
        raw = self.source()
        self.clock.return_value = 29
        with self.assertRaises(ContractError):
            self.resume(raw, target=3)
        self.clock.return_value = 30
        self.assertEqual(self.resume(raw, target=3).checkpoint(), raw)

    def test_domain_and_latest_pin_are_independent_of_snapshot(self):
        raw = self.source()
        for epoch in (0, True, 3., -2, "3", 2**64):
            with self.assertRaises(ContractError):
                recovery.pin(raw, epoch=epoch)
        for head in ((2, self.pin), (True, self.pin), (4, sha256(raw).hexdigest()),
                     (4, recovery.pin(raw, epoch=4)), [4, self.pin], (), (4, None)):
            with self.assertRaises(ContractError):
                self.resume(raw, read_head=lambda: head)
        with self.assertRaises(ContractError):
            self.resume(raw, source_epoch=4)
        with self.assertRaises(ContractError):
            self.resume(raw+b" ")

    def test_second_read_rejects_changed_head_or_domain(self):
        raw = self.source()
        for last in ((4, "0"*64), (5, self.pin), (4., self.pin)):
            head = Mock(side_effect=[(4, self.pin), last])
            with self.subTest(last=last), self.assertRaises(ContractError):
                self.resume(raw, read_head=head)
            self.assertEqual(head.call_count, 2)

    def test_retirement_arriving_during_last_read_is_not_ignored(self):
        raw = self.source()
        reads = []
        def head():
            if reads:
                self.args["decisions"].append(decision(3, "retire"))
            reads.append(1)
            return 4, self.pin
        with self.assertRaises(ContractError):
            self.resume(raw, read_head=head)
        self.assertEqual(len(reads), 2)

    def test_recovery_rejects_changes_to_life_message_utc_or_decisions(self):
        raw = self.source()
        for changes in (dict(activities=[]), dict(now_utc=1), dict(through=1),
                        dict(edition="obsolete"), dict(messages=[]), dict(decisions=[])):
            with self.assertRaises(ContractError):
                self.resume(raw, **changes)
        altered = deepcopy(self.args["messages"])
        altered[0]["text"] += "。"
        with self.assertRaises(ContractError):
            self.resume(raw, messages=altered)

    def test_expired_utc_preferences_do_not_revive_on_new_clock(self):
        raw = self.source(end=1, mode="expiry")
        self.clock.return_value = 3
        restored = self.resume(raw, now_utc=6)
        args = self.follow[0][0]
        args["now_utc"] = 6
        args["decisions"][-1]["at_utc"] = 6
        self.assertEqual(restored.begin(**args)["selected"]["tone"], "warm")

    def test_retirement_survives_restart_and_old_edition_cannot_be_relabelled(self):
        first = self.source()
        last = self.source(end=10)
        with self.assertRaises(ContractError):
            self.resume(first)
        self.clock.return_value = 4
        live = self.resume(last)
        later = dict(self.args, through=11, decisions=self.args["decisions"]+[decision(11)], now_utc=11)
        with self.assertRaisesRegex(ContractError, "retired"):
            live.begin(**later)

    def test_invalid_original_watermark_or_encoding_cannot_be_repaired_by_migration(self):
        raw = self.source()
        for field in (-1, True, 1e16, None):
            data = json.loads(raw)
            report = json.loads(data["pas"]["report"])
            report["watermark"] = field
            data["pas"]["report"] = _encode(report).decode()
            bad = _encode(data)
            self.pin = recovery.pin(bad, epoch=3)
            with self.assertRaises(ContractError):
                self.resume(bad)
        data = json.loads(raw)
        data["pas"]["report"] += " "
        for bad in (raw+b" ", _encode(data), b"{}", b"[1]"):
            self.pin = recovery.pin(bad, epoch=3)
            with self.assertRaises(ContractError):
                self.resume(bad)

    def test_first_head_read_cannot_temporarily_hide_a_withdrawal(self):
        controls = dict(
            decisions=decision(3, "retire"),
            messages=dict(scope="local-room", speaker="reader", id="1", version=2, withdrawn=True),
            activities=dict(scope="local-room", agent="assistant", audience="reader", at_utc=3,
                            id="reading", version=2, phase="withdrawn"))
        for name, pending in controls.items():
            with self.subTest(journal=name):
                raw = self.source()
                journal = self.args[name]
                journal.append(pending)
                reads = []

                def head():
                    if not reads:
                        self.assertIs(journal.pop(), pending)
                    else:
                        journal.append(pending)
                    reads.append(True)
                    return 4, self.pin

                with self.assertRaises(ContractError):
                    self.resume(raw, now_utc=3, read_head=head)

    def test_first_read_cannot_lend_then_remove_a_valid_grant(self):
        raw = self.source()
        row = self.args["messages"][0]
        row["allow_context"] = False
        changes = iter((True, False))

        def head():
            row["allow_context"] = next(changes)
            return 4, self.pin

        with self.assertRaises(ContractError):
            self.resume(raw, read_head=head)

    def test_oversized_host_journal_rejected_before_callback(self):
        raw = self.source()
        for name in ("messages", "activities", "decisions"):
            head = Mock(return_value=(4, self.pin))
            with self.subTest(journal=name):
                with self.assertRaises(ContractError):
                    self.resume(raw, read_head=head, **{name: [self.args[name][0]] * 257})
                head.assert_not_called()

    def test_migration_uses_the_original_reply_dependency_during_clock_reads(self):
        stages = list(deliveries(8, "keep", True))
        live = session()
        args = stages[2][0]
        args["messages"][1]["reply_to"] = ["1", 1]
        for batch, _ in stages[:3]:
            live.begin(**batch)
        raw = live.checkpoint()
        self.pin, self.args = recovery.pin(raw, epoch=3), args
        parent = args["messages"][1]["reply_to"]
        parent[1] = 2
        reads = []

        def head():
            if reads:
                parent[1] = 2
            reads.append(1)
            return 4, self.pin

        def tick():
            parent[1] = 1
            return 3

        self.clock.reset_mock()
        self.clock.side_effect = tick
        with self.assertRaises(ContractError):
            self.resume(raw, read_head=head)
        self.assertTrue(self.clock.called)

    def test_withdrawal_cannot_erase_or_hide_an_earlier_deadline(self):
        for deadline in (None, 30, 50):
            with self.subTest(deadline=deadline):
                self.source(deadline=deadline)
                self.args["messages"].append(dict(scope="local-room", speaker="reader",
                                                  id="1", version=2, withdrawn=True))
                self.args.update(through=3, now_utc=3)
                self.args["decisions"].append(decision(3, "revoke", review=1))
                self.assertIsNone(self.live.begin(**self.args))
                raw = self.live.checkpoint()
                self.pin = recovery.pin(raw, epoch=3)
                with self.assertRaises(ContractError):
                    self.resume(raw, messages=self.args["messages"][:1])
                if deadline is not None:
                    with self.assertRaisesRegex(ContractError, "deadline"):
                        self.resume(raw)
                    del self.args["messages"][0]["expires_at"]
                    with self.assertRaises(ContractError):
                        self.resume(raw)
                else:
                    restored = self.resume(raw)
                    with self.assertRaises(ContractError):
                        restored.begin(**dict(self.args, messages=self.args["messages"][:1]))

    def test_multiple_clock_changes_and_newly_issued_deadline(self):
        raw = self.source()
        for epoch, clock in ((4, 2), (5, 200), (6, 0)):
            self.clock.return_value = clock
            old = raw
            live = self.resume(old, target=epoch, source_epoch=epoch - 1)
            raw = live.checkpoint()
            self.pin = recovery.pin(raw, epoch=epoch)
            with self.assertRaises(ContractError):
                self.resume(old, target=epoch, source_epoch=epoch - 1)
            self.assertIsNone(live.begin(**self.args))
        self.args = self.follow[0][0]
        self.args["messages"][-1]["expires_at"] = 1
        self.assertEqual(live.begin(**self.args)["selected"]["length"], "brief")
        raw = live.checkpoint()
        self.pin = recovery.pin(raw, epoch=6)
        self.clock.return_value = 1
        self.assertIsNone(self.resume(raw, target=6, source_epoch=6).begin(**self.args))
        with self.assertRaisesRegex(ContractError, "deadline"):
            self.resume(raw, target=7, source_epoch=6)

    def test_clock_fails_or_moves_back_while_rebinding(self):
        raw = self.source()
        for times in ((5, 4), (False,), (float("nan"),), (1, 1e16)):
            self.clock.side_effect = times
            with self.assertRaises(ContractError):
                self.resume(raw)
        with self.assertRaises(OSError):
            self.resume(raw, read_head=Mock(side_effect=OSError("host unavailable")))

    def test_open_quote_keeps_report_encoding_and_closure_after_restart(self):
        for opening, closing in zip('“‘「『＂"', '”’」』＂"', strict=True):
            self.clock.return_value = 30
            stages = list(deliveries(8, "keep", True))
            self.args, following = stages[1][0], stages[2][0]
            self.args["messages"][0]["text"] = opening
            following["messages"][-1]["text"] = "我喝了咖啡。" + closing
            live = session()
            live.begin(**stages[0][0])
            live.begin(**self.args)
            raw = live.checkpoint()
            self.pin = recovery.pin(raw, epoch=3)
            self.assertEqual(self.resume(raw, target=3).checkpoint(), raw)
            report = json.loads(json.loads(raw)["pas"]["report"])
            self.assertEqual(report["closing"], [closing])
            expected = live.begin(**following)
            for now in (4, 32):
                with self.subTest(opening=opening, now=now):
                    self.clock.return_value = now
                    restored = self.resume(raw)
                    self.assertIsNone(restored.begin(**self.args))
                    self.assertEqual(restored.begin(**following), expected)
                    closed = json.loads(json.loads(restored.checkpoint())["pas"]["report"])
                    self.assertEqual(closed["closing"], [])
                    self.assertEqual(closed["closures"], [1])

    def test_unescaped_equivalent_report_cannot_be_repaired_by_migration(self):
        stages = list(deliveries(8, "keep", True))
        self.args = stages[1][0]
        self.args["messages"][0]["text"] = "“"
        live = session()
        live.begin(**stages[0][0])
        live.begin(**self.args)
        data = json.loads(live.checkpoint())
        original = data["pas"]["report"]
        data["pas"]["report"] = _encode(json.loads(original)).decode()
        self.assertNotEqual(data["pas"]["report"], original)
        bad = _encode(data)
        self.pin = recovery.pin(bad, epoch=3)
        with self.assertRaises(ContractError):
            self.resume(bad)

    def test_deadline_on_the_51st_most_recent_delivery_is_still_binding(self):
        live = session()
        rows, messages = [], []
        for i in range(1, 52):
            rows.append(decision(i, "review", tone="plain"))
            messages.append(dict(scope="local-room", speaker="peer", id=str(i), version=1,
                                 text="早上好", allow_context=True))
            if i == 1:
                messages[0]["expires_at"] = 50
            self.args = dict(messages=messages, decisions=rows, through=i, now_utc=i, activities=[])
            self.assertIsNone(live.begin(**self.args))
        window = shadow._window(messages, "local-room")
        self.assertEqual((len(window), window[0]["id"]), (50, "2"))
        raw = live.checkpoint()
        self.pin = recovery.pin(raw, epoch=3)
        self.assertEqual(self.resume(raw, target=3).checkpoint(), raw)
        for now in (4, 32):
            self.clock.return_value = now
            with self.assertRaisesRegex(ContractError, "deadline"):
                self.resume(raw)

    def test_scalar_journal_encodes_once_and_checks_both_heads(self):
        raw = self.source(end=8)
        head = Mock(return_value=(4, self.pin))
        with patch.object(recovery, "_encode", wraps=_encode) as encode:
            live = self.resume(raw, read_head=head)
        self.assertEqual(head.call_count, 2)
        self.assertEqual(live.checkpoint(), raw)
        self.assertEqual(sum(type(call.args[0]) is tuple for call in encode.call_args_list), 1)

    def test_canonical_journal_comparison_after_each_read(self):
        def change(args, kind):
            message, review = args["messages"][0], args["decisions"][0]
            if kind == "context":
                message["allow_context"] = 1
            elif kind == "revision":
                review["revision"] = float(review["revision"])
            elif kind == "signed_zero":
                args["activities"][0]["impact"] = -0.0
            elif kind == "nonfinite":
                args["activities"][0]["impact"] = float("nan")
            elif kind == "text":
                message["text"] += " "
            elif kind == "drop_turn":
                args["decisions"].pop()
            elif kind == "drop_message":
                args["messages"].pop()
            elif kind == "reply":
                args["messages"][1]["reply_to"][1] += 1
            elif kind == "tuple":
                args["messages"][1]["reply_to"] = ("1", 1)
            elif kind == "reorder":
                args["decisions"][0] = dict(reversed(review.items()))
            elif kind == "rebuilt":
                args["messages"][0] = json.loads(_encode(message))
            else:
                self.fail(kind)

        for nested in (False, True):
            stages = list(deliveries(8, "keep", True))
            self.args = stages[8][0]
            self.args["activities"][0]["impact"] = 0.0
            if nested:
                self.args["messages"][1]["reply_to"] = ["1", 1]
            self.clock.return_value = 30
            live = session()
            for batch, _ in stages[:9]:
                live.begin(**batch)
            raw = live.checkpoint()
            self.pin = recovery.pin(raw, epoch=3)
            kinds = ("reply", "tuple") if nested else (
                "context", "revision", "signed_zero", "nonfinite", "text", "drop_turn",
                "drop_message", "reorder", "rebuilt")
            for now in (4, 32):
                self.clock.return_value = now
                expected = self.resume(raw).checkpoint()
                for when in (1, 2):
                    for kind in kinds:
                        with self.subTest(kind=kind, when=when, now=now):
                            args = deepcopy(self.args)
                            reads = []

                            def head():
                                reads.append(1)
                                if len(reads) == when:
                                    change(args, kind)
                                return 4, self.pin

                            if kind in ("reorder", "rebuilt", "tuple"):
                                result = self.resume(raw, read_head=head, **args)
                                self.assertEqual(result.checkpoint(), expected)
                                self.assertEqual(len(reads), 2)
                            else:
                                with self.assertRaises(ContractError):
                                    self.resume(raw, read_head=head, **args)
                                self.assertEqual(len(reads), when)
