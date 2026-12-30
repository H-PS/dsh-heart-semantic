"""Exercise semantic edits through the public, append-only focus API."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.integration import focus, shadow
from s90_lanes.integration.scripts.replay_focus47 import cases, message, reference, replay


def intent(key, text, **fields):
    return message(key, text, long_term_intent=True, allow_context=True, **fields)


class RevisionTests(TestCase):
    def setUp(self):
        self.now = 1
        self.session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate",
                                          clock=lambda: self.now)
        self.order = intent("order", "我订了咖啡。")
        self.control = message("change", "我撤回上一句。", allow_context=True)
        self.current = message("next", " 🎈我喝了咖啡。\n")

    def view(self, rows):
        root = self.session.begin(rows)
        view = self.session.snapshot(root)
        self.assertTrue(view["healthy"])
        self.assertEqual(view["pas"]["current"]["text"], rows[-1]["text"])
        return view

    def test_confirmed_only_across_edit_lifetimes(self):
        for name, cue, issue, revised in cases():
            with self.subTest(name=name):
                self.assertEqual(replay(cue, issue), dict(intent_now=not revised, intent_next=not revised,
                                                          pas_next=not revised))

    def test_new_version_rebinds_without_retargeting_old_relative_control(self):
        sibling = intent("sibling", "我买了茶杯。")
        rows = [sibling, self.order, self.control]
        self.assertEqual(self.view(rows)["focus"]["priority"], "correction")
        self.assertEqual(self.view(rows)["pco"]["intent_turns"], [0])
        rows.extend([dict(self.order, version=2), self.current])
        root = self.session.begin(rows)
        self.assertTrue(self.session.claim_recall(root))
        self.assertTrue(self.session.merge(root, [reference("order"), reference("order", 2)]))
        view = self.session.snapshot(root)
        self.assertEqual(view["pco"]["intent_turns"], [0, 2])
        self.assertEqual(view["sources"][2], dict(id="order", version=2, speaker="A"))
        self.assertEqual(view["pas"]["context"], [dict(turn=2, text=self.order["text"])])
        self.assertIsNone(view["sources"][1])

    def test_transitive_reply_chain_but_not_sibling_is_suspended(self):
        rows = [intent("sibling", "我买了茶杯。"), self.order, self.control]
        self.view(rows)
        rows.extend([intent("child", "我收了纸袋。", reply_to=["order", 1]),
                     intent("leaf", "我买了咖啡。", reply_to=["child", 1]), self.current])
        self.assertEqual(self.view(rows)["pco"]["intent_turns"], [0])
        self.assertFalse(self.session.claim_recall(self.session.begin(rows)))

    def test_relative_control_cannot_bridge_private_gap(self):
        rows = [self.order, message("hidden", "我买了书。"), self.control]
        view = self.view(rows)
        self.assertEqual(view["pco"]["intent_turns"], [0])
        self.assertNotEqual(view["focus"]["priority"], "correction")
        self.assertIsNone(view["sources"][1])

    def test_batch_replay_never_moves_a_relative_edit_across_a_missing_version(self):
        previous = intent("second", "我订了红茶。")
        for cue in ("我撤回上一句。", "我说错了，我买了茶叶。"):
            for update in (dict(reference("second", 2), withdrawn=True), dict(previous, version=2)):
                with self.subTest(cue=cue, withdrawn=update.get("withdrawn", False)):
                    session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate")
                    rows = [self.order, previous, dict(self.control, text=cue), update, self.current]
                    root = session.begin(rows)
                    view = session.snapshot(root)
                    self.assertIn(0, view["pco"]["intent_turns"])
                    self.assertTrue(session.claim_recall(root))
                    self.assertTrue(session.merge(root, [reference("order")]))
                    self.assertEqual(session.snapshot(root)["pas"]["context"],
                                     [dict(turn=0, text=self.order["text"])])

    def test_missing_edit_predecessor_hides_dependent_replies_not_named_cancellation(self):
        gap = message("private", "我买了书。")
        child = intent("child", "我买了咖啡。", reply_to=["change", 1])
        view = self.view([self.order, gap, self.control, child, self.current])
        self.assertEqual(view["pco"]["intent_turns"], [0])
        self.assertEqual(view["sources"][1:4], [None, None, None])
        rows = [self.order, gap, self.control, child, self.current,
                message("named", "我取消咖啡。", allow_context=True)]
        self.assertEqual(self.view(rows)["pco"]["intent_turns"], [])

    def test_redelivery_is_not_a_gap_and_expired_controls_stay_retired(self):
        rows = [self.order, dict(self.order), dict(self.control, expires_at=2)]
        self.assertEqual(self.view(rows)["pco"]["intent_turns"], [])
        self.now = 3
        self.assertEqual(self.view([*rows, self.current])["pco"]["intent_turns"], [])

    def test_expiring_relative_parent_closes_recall_even_after_packing(self):
        parent = dict(self.order, expires_at=2)
        replacement = message("new", "算了。", allow_context=True)
        child = intent("child", "我买了咖啡。", reply_to=["new", 1])
        root = self.session.begin([parent, replacement, child, self.current])
        self.assertTrue(self.session.claim_recall(root))
        self.assertTrue(self.session.merge(root, [reference("child")]))
        self.assertEqual(self.session.snapshot(root)["pas"]["context"], [dict(turn=2, text=child["text"])])
        self.now = 2
        view = self.session.snapshot(root)
        self.assertEqual(view["sources"][:3], [None] * 3)
        self.assertEqual(view["pco"]["intent_turns"], [])
        self.assertEqual(view["pas"]["context"], [])
        self.assertEqual(view["association"], [])

    def test_filtered_relative_chain_at_window_and_journal_limits(self):
        for length in (50, 51, 256):
            with self.subTest(length=length):
                session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate")
                filler = [message(str(index), "好。") for index in range(length - 6)]
                other = message("other", "我买了书。", speaker="B", allow_context=True)
                child = intent("child", "我买了咖啡。", reply_to=["change", 1])
                leaf = intent("leaf", "我收了咖啡。", reply_to=["child", 1])
                rows = [*filler, self.order, other, self.control, child, leaf, self.current]
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as analyze:
                    root = session.begin(rows)
                self.assertEqual(analyze.call_count, 1)
                self.assertEqual([row["text"] for row in analyze.call_args.args[0]],
                                 [self.order["text"], self.current["text"]])
                view = session.snapshot(root)
                self.assertEqual(view["pco"]["intent_turns"], [44])
                self.assertEqual(view["sources"][45:49], [None] * 4)
                self.assertTrue(session.claim_recall(root))
                self.assertTrue(session.merge(root, [reference("order"), reference("leaf")]))
                self.assertEqual(session.snapshot(root)["pas"]["context"], [dict(turn=44, text=self.order["text"])])

    def test_recall_deadline_can_shorten_but_not_extend_relative_evidence(self):
        control = message("new", "不用了。", allow_context=True)
        child = intent("child", "我买了咖啡。", reply_to=["new", 1])
        root = self.session.begin([self.order, control, child, self.current])
        self.assertTrue(self.session.claim_recall(root))
        self.assertTrue(self.session.merge(root, [dict(reference("order"), expires_at=2), reference("child")]))
        self.assertTrue(self.session.snapshot(root)["pas"]["context"])
        self.now = 2
        self.assertEqual(self.session.snapshot(root)["pas"]["context"], [])

    def test_unrelated_and_nonasserted_controls_keep_their_own_reply_chains(self):
        for _, cue, _, revised in cases():
            if revised:
                continue
            with self.subTest(cue=cue):
                session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate")
                rows = [self.order, message("private", "之前那条。"), dict(self.control, text=cue),
                        intent("child", "我买了茶杯。", reply_to=["change", 1]), self.current]
                view = session.snapshot(session.begin(rows))
                self.assertEqual(view["pco"]["intent_turns"], [0, 3])
                self.assertEqual(view["sources"][2]["id"], "change")

    def test_superseded_decode_cannot_publish_a_tombstone(self):
        rows = [self.order, self.control]
        entered, release = Event(), Event()
        original = shadow.analyze_dialogue

        def delayed(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            self.assertTrue(release.wait(5))
            return result

        with ThreadPoolExecutor(1) as executor:
            with patch.object(shadow, "analyze_dialogue", side_effect=delayed):
                future = executor.submit(self.session.begin, rows)
                self.assertTrue(entered.wait(5))
            try:
                updated = [*rows, dict(self.control, version=2, text="我没有取消咖啡。")]
                self.assertEqual(self.view(updated)["pco"]["intent_turns"], [0])
            finally:
                release.set()
            self.assertIsNone(future.result(timeout=5))
        self.assertEqual(self.view([*updated, self.current])["pco"]["intent_turns"], [0])
