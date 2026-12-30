"""Named controls obey their bound version through publication and recall."""
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.integration import focus, shadow
from s90_lanes.integration.scripts.replay_focus47 import message, reference
from s90_lanes.integration.scripts.replay_focus48 import journal, replay


class NamedDeadlineTests(TestCase):
    def setUp(self):
        self.now = 1
        self.session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate",
                                          clock=lambda: self.now)

    def test_physical_expiry_and_local_recall_limits(self):
        for named in (True, False):
            for source in ("journal", "recall"):
                for stage in ("before", "after"):
                    with self.subTest(named=named, source=source, stage=stage):
                        pair = replay(named, 2, source, stage)
                        for phase, snapshot in pair.items():
                            live = not named or source == "recall"
                            self.assertEqual(snapshot, dict(
                                child_pco=live, child_visible=live,
                                child_pas=live and (not named or phase == "rebuilt"),
                                sibling_pco=True, sibling_pas=True, order_pco=not named and source == "recall"))

    def test_full_window_expires_all_46_edges_without_another_decode(self):
        rows = journal(True, 46, expires=True)
        self.assertEqual(len(rows), 50)
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            root = self.session.begin(rows)
            self.assertTrue(self.session.claim_recall(root))
            self.assertTrue(self.session.merge(root, [reference("child"), reference("other")]))
            self.assertEqual(self.session.snapshot(root)["pco"]["intent_turns"], [47, 48])
            self.now = 2
            result = self.session.snapshot(root)
            self.assertEqual(result["sources"][:48], [None] * 48)
            self.assertEqual(result["pco"]["intent_turns"], [48])
            self.assertEqual(result["pas"]["context"], [dict(turn=48, text=rows[48]["text"])])
            self.assertEqual(run.call_count, 1)
        later = self.session.begin([*rows, dict(rows[-1], id="again")])
        self.assertEqual(self.session.snapshot(later)["pco"]["intent_turns"], [47])

    def test_expired_order_blocks_current_reply_but_preserves_raw_input(self):
        rows = journal(True, 1, expires=True)
        rows[-1]["reply_to"] = ["child", 1]
        root = self.session.begin(rows)
        self.assertTrue(self.session.snapshot(root)["authorized"])
        self.assertTrue(self.session.claim_recall(root))
        self.now = 2
        self.assertFalse(self.session.merge(root, [reference("other")]))
        final = self.session.snapshot(root)
        self.assertFalse(final["authorized"])
        self.assertEqual(final["focus"]["events"], [])
        self.assertEqual(final["pas"]["context"], [])
        self.assertEqual(final["pas"]["current"]["text"], rows[-1]["text"])
        self.assertEqual(final["recall"], "expired")

    def test_physical_expiry_while_callback_is_packing(self):
        rows = journal(True, 1, expires=True)
        root = self.session.begin(rows)
        self.assertTrue(self.session.claim_recall(root))
        pack = focus.association._pack

        def delayed(*args, **kwargs):
            result = pack(*args, **kwargs)
            self.now = 2
            return result

        with patch.object(focus.association, "_pack", side_effect=delayed):
            self.assertFalse(self.session.merge(root, [reference("child")]))
        self.assertEqual(self.session.snapshot(root)["pas"]["context"], [])
        self.assertFalse(self.session.claim_recall(root))

    def test_recall_limits_check_both_ends_without_rewriting_journal_authority(self):
        for dependent in (True, False):
            for expires in (1, 2):
                with self.subTest(dependent=dependent, expires=expires):
                    self.now = 1
                    session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate",
                                                 clock=lambda: self.now)
                    rows = journal(True, 1, expires=False)
                    if dependent:
                        rows[-1]["reply_to"] = ["child", 1]
                    root = session.begin(rows)
                    self.assertTrue(session.claim_recall(root))
                    refs = [reference("other"), dict(reference("order"), expires_at=expires)]
                    self.assertEqual(session.merge(root, refs), not dependent or expires > 1)
                    self.now = 2
                    result = session.snapshot(root)
                    self.assertTrue(result["authorized"])
                    self.assertEqual(result["pco"]["intent_turns"], [2, 3])
                    self.assertEqual(bool(result["pas"]["context"]), not dependent)
                    self.assertEqual(bool(result["association"]), not dependent)
                    self.assertFalse(session.claim_recall(root))

    def test_second_named_edit_is_not_lost_on_origin_withdrawal(self):
        for first in ("我订了咖啡。我买了红茶。", "我买了咖啡，又订了红茶。"):
            session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate")
            rows = [message("order", first, allow_context=True, long_term_intent=True),
                    message("cancel-a", "我取消咖啡。", allow_context=True),
                    message("cancel-b", "我取消红茶。", allow_context=True),
                    message("child", "我买了鲜花。", reply_to=["cancel-b", 1], allow_context=True,
                            long_term_intent=True),
                    message("independent", "我订了鲜花。", allow_context=True, long_term_intent=True),
                    message("next", "我带了鲜花。")]
            with self.subTest(first=first):
                root = session.begin(rows)
                self.assertEqual(session.snapshot(root)["pco"]["intent_turns"], [3, 4])
                rows.extend([dict(reference("order", 2), withdrawn=True), dict(rows[-1], id="again")])
                root = session.begin(rows)
                self.assertTrue(session.claim_recall(root))
                self.assertTrue(session.merge(root, [reference("child"), reference("independent")]))
                view = session.snapshot(root)
                self.assertEqual(view["sources"][:3], [None] * 3)
                self.assertEqual(view["pco"]["intent_turns"], [3])
                self.assertEqual(view["pas"]["context"], [dict(turn=3, text=rows[4]["text"])])
