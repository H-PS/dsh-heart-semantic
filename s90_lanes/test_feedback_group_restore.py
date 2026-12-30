"""The group pin includes silent peers and is held independently by the host."""
from hashlib import sha256
import json
from unittest import TestCase

from scripts.feedback_group_cases import counts, localize, logs, member, undo
from scripts.replay_feedback102 import message
from s90_integrated.schema import ContractError
from s90_lanes.feedback_group import FeedbackGroup
from s90_lanes.test_feedback_group import group, read, separate


def save(records, now=30):
    live = group(*records)
    read(live, records, now=now)
    return live.checkpoint()


def resume(raw, records, **changes):
    options = dict(expected_sha256=sha256(raw).hexdigest(), group="room",
                   members=[member(n) for n in reversed(records)], records=records,
                   through=counts(records), audience="left", now_utc=30)
    return FeedbackGroup.restore_and_project(raw, **dict(options, **changes))


class GroupRestoreTests(TestCase):
    def test_unchosen_peer_undo_cannot_be_replaced_on_restart(self):
        records = logs()
        records["right"].append(undo("right", records["right"]))
        raw = save(records)
        records["right"][-1] = localize("right", [message(8, "unrelated")])[0]
        self.assertTrue(separate(records, "right")["feedback"])
        with self.assertRaises(ContractError):
            resume(raw, records)

    def test_new_tail_applied_before_first_read_and_pinned_as_one_unit(self):
        records = logs(True)
        initial = save(records)
        records["right"].append(undo("right", records["right"]))
        live, packet = resume(initial, records, audience="right")
        self.assertFalse(packet["feedback"])
        self.assertEqual(read(live, records), separate(records, "left"))
        raw = live.checkpoint()
        self.assertEqual(raw, save(records))
        self.assertNotEqual(raw, initial)
        with self.assertRaises(ContractError):
            resume(initial, records, expected_sha256=sha256(raw).hexdigest())
        with self.assertRaises(ContractError):
            resume(raw, records, now_utc=29)
        with self.assertRaises(ContractError):
            resume(save(records, 450), records, now_utc=449)
        self.assertFalse(resume(raw, records, now_utc=450)[1]["feedback"])

    def test_owners_rechecked_across_new_tails_and_after_retirement(self):
        records = logs()
        saved = {"left": records["left"] + [undo("left", records["left"])], "right": []}
        raw = save(saved)
        records["left"] = saved["left"]
        records["right"][4]["evidence"] = records["left"][4]["evidence"]
        for who in records:
            with self.assertRaises(ContractError):
                resume(raw, records, audience=who)

    def test_empty_logs_still_pin_the_entire_roster_and_group(self):
        records = dict(left=[], right=[], third=[])
        raw = save(records)
        self.assertEqual(resume(raw, records)[0].checkpoint(), raw)
        for smaller in (dict(left=[], right=[]), dict(left=[], right=[], other=[])):
            with self.assertRaises(ContractError):
                resume(raw, smaller)
        with self.assertRaises(ContractError):
            resume(raw, records, group="another room")
        members = [member(n) for n in records]
        members[2]["effect_binding"]["target"] = "new-target"
        with self.assertRaises(ContractError):
            resume(raw, records, members=members)

    def test_fresh_or_failed_group_has_no_exportable_snapshot(self):
        live = group()
        with self.assertRaises(ContractError):
            live.checkpoint()
        records = logs()
        read(live, records)
        self.assertTrue(live.checkpoint())
        records["right"].append(dict(undo("right", records["right"]), actor="left"))
        with self.assertRaises(ContractError):
            read(live, records)
        with self.assertRaises(ContractError):
            live.checkpoint()

    def test_malformed_noncanonical_and_oversized_checkpoints(self):
        records = logs()
        raw = save(records)
        for invalid in (b"{}", b"null", b"x"*10000, b"[]", b"\xff", b"[", b"", raw+b" ",
                        json.dumps(json.loads(raw), indent=2).encode()):
            with self.assertRaises(ContractError):
                resume(invalid, records)
        for pin in (False, None, b"", "000"):
            with self.assertRaises(ContractError):
                resume(raw, records, expected_sha256=pin)

    def test_private_pin_retains_no_message_or_member_names(self):
        records = logs(True)
        live = group()
        read(live, records)
        expected = live.checkpoint()
        records["left"][5]["text"] = "replaced"
        self.assertEqual(expected, live.checkpoint())
        text = expected.decode()
        for field in ("room", "left", "right", "assistant", "document", "delivery-", "小草", "小花"):
            self.assertNotIn(field, text)

    def test_maximum_roster_and_full_length_streams(self):
        records = {}
        for i in range(16):
            name = "left" if i == 0 else f"user-{i}"
            records[name] = localize(name, [message(n, f"item-{n}") for n in range(1, 257)])
        raw = save(records, now=256)
        self.assertLessEqual(len(raw), 512)
        live, view = resume(raw, records, now_utc=256)
        self.assertEqual(live.checkpoint(), raw)
        self.assertEqual(view["through"], 256)
        records["user-1"].extend(localize("user-1", [message(257, "overflow")]))
        with self.assertRaises(ContractError):
            read(live, records, now=257)

    def test_future_prefix_and_ambiguous_vectors_rejected_even_with_exact_pin(self):
        records = logs()
        snapshot = json.loads(save(records))
        for change in (dict(lengths=[True, 7]), dict(lengths=[]), dict(lengths=[7, 8]),
                       dict(lengths=[7, -1]), dict(lengths="77"), dict(as_of_utc=False),
                       dict(as_of_utc=6), dict(extra=0), dict(schema="other")):
            raw = json.dumps(dict(snapshot, **change), sort_keys=True, separators=(",", ":")).encode()
            with self.assertRaises(ContractError):
                resume(raw, records)

    def test_concurrent_checkpoint_cannot_observe_half_an_update(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch
        from s90_lanes.feedback import FeedbackSession

        records = logs()
        live = group()
        read(live, records)
        old = live.checkpoint()
        for name, rows in records.items():
            rows.append(undo(name, rows))
        expected = save(records)
        self.assertNotEqual(expected, old)
        second, resume_read, requested = Event(), Event(), Event()
        original = FeedbackSession.project

        def hold(child, rows, **kwargs):
            if rows[0]["audience"] == "right":
                second.set()
                self.assertTrue(resume_read.wait(5))
            return original(child, rows, **kwargs)

        def export():
            requested.set()
            return live.checkpoint()

        with patch.object(FeedbackSession, "project", hold), ThreadPoolExecutor(2) as pool:
            reader = pool.submit(read, live, records)
            try:
                self.assertTrue(second.wait(5))
                writer = pool.submit(export)
                self.assertTrue(requested.wait(5))
                self.assertFalse(writer.done())
            finally:
                resume_read.set()
            self.assertFalse(reader.result()["feedback"])
            self.assertEqual(writer.result(), expected)
