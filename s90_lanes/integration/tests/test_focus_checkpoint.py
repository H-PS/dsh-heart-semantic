"""Host-pinned restriction recovery without replaying text or callback authority."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import focus, shadow
from s90_lanes.integration.scripts.replay_focus47 import message, reference
from s90_lanes.integration.tests.test_focus49 import intent


def head(payload):
    return sha256(payload).hexdigest()


class CheckpointTests(TestCase):
    def setUp(self):
        self.now = 2
        self.options = dict(scope="room", self_speaker="A", mode="candidate", clock=lambda: self.now)
        self.s = focus.FocusSession(**self.options)
        self.order = intent("private-order-id", "我订了咖啡。", expires_at=10)
        self.control = message("change", "我取消咖啡。", allow_context=True)
        self.prefix = [self.order, self.control]
        self.query = message("new", " 🪭我喝了咖啡。\n")
        self.root = self.s.begin(self.prefix)
        self.payload = self.s.checkpoint()

    def restore(self, payload=None, **options):
        payload = self.payload if payload is None else payload
        return focus.FocusSession(**(self.options | dict(checkpoint=payload,
                                  checkpoint_sha256=head(payload)) | options))

    def test_direct_append_cannot_reactivate_after_control_withdrawal(self):
        rows = [*self.prefix, dict(reference("change", 2), withdrawn=True), self.query]
        for mode in ("baseline", "candidate"):
            with self.subTest(mode=mode):
                restored = self.restore(mode=mode)
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                    now = restored.begin(rows)
                    self.assertIs(restored.begin(rows), now)
                    self.assertIsNone(restored.snapshot(self.root))
                    self.assertFalse(restored.claim_recall(now))
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[0], [dict(speaker="A", text=self.query["text"])])
                self.assertEqual(restored.snapshot(now)["pco"]["intent_turns"], [])
                fresh = self.restore(restored.checkpoint())
                new_rows = [*rows, dict(self.order, version=2), dict(self.query, id="again")]
                view = fresh.snapshot(fresh.begin(new_rows))
                self.assertEqual([view["sources"][i] for i in view["pco"]["intent_turns"]],
                                 [dict(speaker="A", id=self.order["id"], version=2)])

    def test_pending_recall_cancellation_and_duplicate_prefix(self):
        s = focus.FocusSession(**self.options)
        rows = [self.order, dict(self.query, allow_context=True, long_term_intent=True)]
        root = s.begin(rows)
        self.assertTrue(s.claim_recall(root))
        in_flight = s.checkpoint()
        copy = self.restore(in_flight)
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            self.assertIsNone(copy.begin([self.order, dict(self.order, expires_at=10), rows[1]]))
            self.assertFalse(copy.merge(root, [reference(self.order["id"])]))
            self.assertFalse(copy.claim_recall(root))
        self.assertTrue(s.cancel(root))
        cancelled = s.checkpoint()
        self.assertNotEqual(in_flight, cancelled)
        with self.assertRaises(ContractError):
            self.restore(in_flight, checkpoint_sha256=head(cancelled))
        copy = self.restore(cancelled)
        child = intent("child", "我买了咖啡。", reply_to=["new", 1])
        view = copy.snapshot(copy.begin([*rows, child, dict(self.query, id="later")]))
        self.assertEqual(view["pco"]["intent_turns"], [0])
        self.assertEqual(view["sources"][1:3], [None, None])

    def test_no_plaintext_and_no_implicit_cold_start(self):
        for phrase in ("room", "private-order-id", "change", "咖啡", "我取消"):
            self.assertNotIn(phrase.encode(), self.payload)
        for args in (dict(checkpoint=None, checkpoint_sha256=None), dict(checkpoint=self.payload),
                     dict(checkpoint_sha256=head(self.payload)), dict(checkpoint=b"")):
            with self.assertRaises(ContractError):
                focus.FocusSession(**self.options, **args)
        for options in (dict(scope="other"), dict(self_speaker="B"), dict(checkpoint_sha256="")):
            with self.assertRaises(ContractError):
                self.restore(**options)
        self.now = 1
        with self.assertRaises(ContractError):
            self.restore().begin(self.prefix)

    def test_refuse_invalid_records_even_if_rehashed(self):
        for update in (dict(count=True), dict(count=257), dict(watermark=-1),
                       dict(revisions=[[1, 0]]), dict(revisions=[[0, 1]] * 2),
                       dict(cancelled=[True]), dict(unresolved=[2]), dict(extra=0)):
            body = json.dumps(json.loads(self.payload) | update, sort_keys=True,
                              separators=(",", ":")).encode()
            with self.assertRaises(ContractError):
                self.restore(body)
        for body in (b"{", self.payload + b" ", b"x"*530000):
            with self.assertRaises(ContractError):
                self.restore(body)

    def test_wrong_prefix_denied_before_decode_and_can_retry(self):
        s = self.restore()
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            for change in (dict(allow_context=False, long_term_intent=False),
                           dict(long_term_intent=False), dict(world="fiction"), dict(expires_at=11),
                           dict(speaker="B"), dict(text="我订了咖啡。 ")):
                with self.assertRaises(ContractError):
                    s.begin([dict(self.order, **change), self.control, self.query])
            with self.assertRaises(ContractError):
                s.begin([self.order])
            self.assertIsNone(s.begin([dict(self.order, expires_at=10.0), self.control]))
            self.assertEqual(s.checkpoint(), self.payload)

    def test_cannot_checkpoint_unpublished_or_superseded_build(self):
        other = focus.FocusSession(**self.options)
        for s in (other, self.restore()):
            with self.assertRaises(ContractError):
                s.checkpoint()

        def fail(*args):
            with self.assertRaises(ContractError):
                other.checkpoint()
            raise RuntimeError

        with patch.object(focus, "_build", side_effect=fail), self.assertRaises(RuntimeError):
            other.begin(self.prefix)
        with self.assertRaises(ContractError):
            other.checkpoint()
        self.assertTrue(other.begin(self.prefix))
        self.assertEqual(other.checkpoint(), self.payload)

    def test_maximum_prefix_retains_exact_positions_across_window_eviction(self):
        rows = [message(str(i), "好。") for i in range(252)] + self.prefix
        s = focus.FocusSession(**self.options)
        s.begin(rows)
        payload = s.checkpoint()
        self.assertEqual(json.loads(payload)["revisions"], [[252, 253]])
        copy = self.restore(payload)
        rows += [dict(reference("change", 2), withdrawn=True), self.query]
        self.assertEqual(copy.snapshot(copy.begin(rows))["pco"]["intent_turns"], [])
        final = self.restore(copy.checkpoint())
        self.assertIsNone(final.begin(rows))
        with self.assertRaises(ContractError):
            final.begin([*rows, dict(self.query, id="overflow")])
