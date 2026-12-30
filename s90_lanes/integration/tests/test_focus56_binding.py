"""A published no-match must survive changes to the visible context."""
import json
from unittest import TestCase
from unittest.mock import patch

from scripts.verify_focus49 import OWNER, SCOPE, post, read, ref
from s90_lanes.integration import focus_host, shadow
from s90_lanes.integration.tests.test_focus50_host import Store


class PublicationBindingTests(TestCase):
    def send(self, row):
        self.rows.append(row)
        root = self.session.begin(self.rows)
        self.assertIs(self.session.begin(self.rows), root)
        self.assertEqual(self.store.writes, len(self.rows))
        return root

    def restore(self):
        self.session = focus_host.resume(prefix=self.rows, **self.opts, **self.store.options())
        self.assertIsNone(self.session.begin(self.rows))

    def revisions(self):
        return json.loads(self.store.latest)["revisions"]

    def start(self, cue, *, gaps=47, ack="嗯。"):
        self.rows = []
        self.store = Store()
        self.opts = dict(scope=SCOPE, self_speaker=OWNER, clock=lambda: 1, publish=self.store.save)
        self.session = focus_host.create(**self.opts)
        self.send(post("parent", "嗯。"))
        for index in range(gaps):
            self.assertIsNone(self.send(post(f"gap{index}", "好。", speaker="peer")))
        self.order = post("coffee", "我订了咖啡。", True, reply_to=["parent", 1])
        self.send(self.order)
        self.send(post("ack", ack, expires_at=8))
        root = self.send(post("control", cue))
        self.assertEqual(self.session.snapshot(root)["pas"]["current"]["text"], cue)
        if gaps == 47:
            self.assertEqual(self.revisions(), [])
            self.assertEqual(json.loads(self.store.latest)["unresolved"], [])
        self.restore()
        for gap in self.rows[1:5]:
            self.assertIsNone(self.send(dict(ref(gap), version=2, withdrawn=True)))
        self.restore()

    def query(self, expected, revisions):
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            root = self.send(post("query", " 🪭我喝了咖啡。\n"))
        self.assertEqual(run.call_count, 1)
        if self.session.claim_recall(root):
            self.session.merge(root, [ref(self.order)])
        self.assertEqual(read(self.session, root, self.rows), dict(pco=expected, pas=expected))
        self.assertEqual(self.revisions(), revisions)

    def test_visible_predecessor_grants_no_late_confirmation(self):
        for cue in ("算了。", "我取消了。", "不用了。"):
            for ack in ("嗯。", "🤯"):
                with self.subTest(cue=cue, ack=ack):
                    self.start(cue, ack=ack)
                    self.query(["coffee.1"], [])

    def test_new_reply_inherits_the_ack_deadline_but_cannot_confirm_the_old_edit(self):
        self.start("算了。")
        reply = self.send(post("leaf", "收到。", reply_to=["control", 1]))
        self.assertTrue(self.session.snapshot(reply)["authorized"])
        self.assertEqual(reply.expires_at, 8)
        self.restore()
        self.query(["coffee.1"], [])

    def test_current_implicit_edit_cannot_jump_an_omitted_control(self):
        self.start("算了。")
        self.send(post("another", "我取消了。"))
        self.assertEqual(self.revisions(), [])
        self.restore()
        self.query(["coffee.1"], [])

    def test_fresh_named_control_and_original_confirmations_still_take_effect(self):
        self.start("算了。")
        root = self.send(post("fresh", "我取消咖啡。"))
        self.assertEqual(self.session.snapshot(root)["focus"]["priority"], "correction")
        self.restore()
        self.query([], [[48, 55]])
        self.start("算了。", gaps=46)
        self.query([], [[47, 49]])
        self.start("我没有取消。")
        self.query(["coffee.1"], [])

    def test_standalone_denial_is_not_a_pending_edit_on_an_older_order(self):
        for cue in ("我并未撤销。", "我没取消！", "本人从未取消。"):
            with self.subTest(cue=cue):
                self.start(cue)
                self.query(["coffee.1"], [])

    def test_uncertain_controls_keep_the_consumer_veto_without_retiring_the_intent(self):
        for cue in ("我不是没取消。", "我没有取消吗？", "我没取消，我取消了。", "我没有取消，倒是他撤销了。"):
            with self.subTest(cue=cue):
                self.start(cue)
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                    root = self.send(post("query", "我喝了咖啡。"))
                self.assertIn(cue, [row["text"] for row in run.call_args.args[0]])
                self.assertFalse(self.session.claim_recall(root))
                self.assertEqual(read(self.session, root, self.rows), dict(pco=["coffee.1"], pas=[]))
                self.assertEqual(self.revisions(), [])
