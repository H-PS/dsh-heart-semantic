"""Paired reply branches through disposable and published focus recovery."""
from hashlib import sha256
from itertools import product
import json
from unittest import TestCase
from unittest.mock import patch

from scripts.verify_focus49 import OWNER, SCOPE, post, read, ref
from s90_lanes.integration import focus, focus_host, shadow
from s90_lanes.integration.tests.test_focus50_host import Store


class ReplyRecoveryTests(TestCase):
    def start(self, hosted, direct):
        self.hosted = hosted
        self.rows = []
        self.now = 1
        self.opts = dict(scope=SCOPE, self_speaker=OWNER, clock=lambda: self.now)
        if hosted:
            self.store = Store()
            self.opts["publish"] = self.store.save
            self.session = focus_host.create(**self.opts)
        else:
            self.opts["mode"] = "candidate"
            self.session = focus.FocusSession(**self.opts)
        self.append(post("coffee", "我订了咖啡。", True))
        self.append(post("tea", "我订了红茶。", True, expires_at=4))
        link = dict(reply_to=["tea", 1]) if direct else {}
        control = self.append(post("control", "我取消红茶。", **link))
        self.assertEqual(self.revisions(), [[1, 2]])
        self.assertTrue(self.session.snapshot(control)["authorized"])
        self.restart()

    def append(self, row):
        self.rows.append(row)
        root = self.session.begin(self.rows)
        self.assertIs(self.session.begin(self.rows), root)
        if self.hosted:
            self.assertEqual(self.store.writes, len(self.rows))
        return root

    def revisions(self):
        body = self.store.latest if self.hosted else self.session.checkpoint()
        return json.loads(body)["revisions"]

    def restart(self):
        if self.hosted:
            self.session = focus_host.resume(prefix=self.rows, **self.opts, **self.store.options())
        else:
            body = self.session.checkpoint()
            self.session = focus.FocusSession(**self.opts, checkpoint=body,
                                              checkpoint_sha256=sha256(body).hexdigest())
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            self.assertIsNone(self.session.begin(self.rows))

    def blocked(self, row):
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            root = self.append(row)
        if self.hosted:
            self.assertIsNone(root)
            decode.assert_not_called()
        else:
            view = self.session.snapshot(root)
            self.assertFalse(view["authorized"])
            self.assertEqual(view["pas"]["current"]["text"], row["text"])
            self.assertEqual(view["pco"]["intent_turns"], [])
            self.assertFalse(self.session.claim_recall(root))
        self.assertEqual(self.revisions(), [[1, 2]])

    def query(self, keep):
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            root = self.append(post("query", " 🐝我喝了咖啡。\n"))
        self.assertEqual(decode.call_count, 1)
        if keep:
            # On a later valid turn the invalid control cannot be decoded again.
            self.assertNotIn("我取消咖啡。", [t["text"] for t in decode.call_args.args[0]])
        # A valid correction may still be a recall cue. Return only the
        # coffee order's exact reference and verify that particular source.
        if self.session.claim_recall(root):
            self.assertEqual(self.session.merge(root, [ref(self.rows[0])]), keep)
        self.assertFalse(self.session.claim_recall(root))
        expected = ["coffee.1"] if keep else []
        self.assertEqual(read(self.session, root, self.rows), dict(pco=expected, pas=expected))

    def test_replies_to_retired_origin_and_live_control_diverge_after_restart(self):
        # Only the explicit parent differs. A direct reply may itself be the
        # confirmed control, which must remain valid along with its own replies.
        for hosted, direct, depth, parent in product((True, False), (False, True), (0, 2),
                                                      ("tea", "control")):
            with self.subTest(hosted=hosted, direct=direct, depth=depth, parent=parent):
                self.start(hosted, direct)
                previous = parent
                for index in range(depth + 1):
                    text = "我取消咖啡。" if index == depth else "嗯。"
                    row = post(f"branch{index}", text, reply_to=[previous, 1])
                    if parent == "tea":
                        self.blocked(row)
                    else:
                        root = self.append(row)
                        self.assertTrue(self.session.snapshot(root)["authorized"])
                        self.assertEqual(self.session.snapshot(root)["focus"]["expires_at"], 4)
                    self.restart()
                    previous = row["id"]
                expected = [[1, 2]] if parent == "tea" else [[0, 3 + depth], [1, 2]]
                self.assertEqual(self.revisions(), expected)
                self.query(keep=parent == "tea")
                self.assertEqual(self.revisions(), expected)

    def test_redirected_new_version_can_confirm_without_rebinding_old_reply(self):
        for hosted in (True, False):
            with self.subTest(hosted=hosted):
                self.start(hosted, False)
                rejected = post("edit", "我取消咖啡。", reply_to=["tea", 1])
                self.blocked(rejected)
                self.restart()
                replacement = self.append(dict(rejected, version=2, reply_to=["control", 1]))
                self.assertTrue(self.session.snapshot(replacement)["authorized"])
                self.assertEqual(self.revisions(), [[0, 4], [1, 2]])
                self.now = 4
                self.restart()
                self.query(keep=False)
                self.assertEqual(self.revisions(), [[0, 4], [1, 2]])

    def test_first_projection_applies_controls_in_journal_order(self):
        # Both confirmations are discovered in one decode. The coffee
        # predicate occurs first, but the tea cancellation precedes its reply.
        for parent, ending in product(("tea", "control"), ("reply", "query")):
            with self.subTest(parent=parent, ending=ending):
                self.hosted = False
                self.opts = dict(scope=SCOPE, self_speaker=OWNER, mode="candidate", clock=lambda: 1)
                self.session = focus.FocusSession(**self.opts)
                self.rows = [post("coffee", "我订了咖啡。", True), post("tea", "我订了红茶。", True),
                             post("control", "我取消红茶。"), post("step", "嗯。", reply_to=[parent, 1]),
                             post("reply", "我取消咖啡。", reply_to=["step", 1])]
                if ending == "query":
                    self.rows.append(post("now", "我喝了咖啡。"))
                root = self.session.begin(self.rows)
                keep = parent == "tea"
                expected = [[1, 2]] if keep else [[0, 4], [1, 2]]
                self.assertEqual(self.revisions(), expected)
                view = self.session.snapshot(root)
                self.assertEqual(view["authorized"], not keep or ending == "query")
                if ending == "query":
                    self.assertEqual(view["pco"]["intent_turns"], [0] if keep else [])
                self.restart()
                self.query(keep=keep)
                self.assertEqual(self.revisions(), expected)

    def test_missing_relative_predecessor_cannot_issue_a_durable_reply_handle(self):
        # The edit itself can still be displayed. Its predecessor was already
        # denied and cannot give this otherwise unrelated branch authority.
        for direct in (False, True):
            with self.subTest(direct=direct):
                self.start(True, direct)
                self.blocked(post("bad", "我订了花茶。", True, reply_to=["tea", 1]))
                edit = post("relative", "我撤回上一句。")
                current = self.append(edit)
                self.assertEqual(self.session.snapshot(current)["pas"]["current"]["text"], edit["text"])
                self.assertEqual(self.revisions(), [[1, 2]])
                self.restart()
                self.blocked(post("middle", "嗯。", reply_to=["relative", 1]))
                self.restart()
                self.blocked(post("leaf", "我取消咖啡。", reply_to=["middle", 1]))
                self.restart()
                self.query(keep=True)

    def test_unconfirmed_predecessor_disappearing_does_not_block_unrelated_controls(self):
        # No predicate on the acknowledgement means no confirmed semantic
        # edit edge. Relative controls still depend on its exact ordinal.
        for change, cue in product(("expire", "replace", "withdraw", "live"),
                                   ("我撤回上一句。", "我说错了，我买了绿茶。",
                                    "我没有撤回上一句。", "她说：“我撤回上一句。”")):
            with self.subTest(change=change, cue=cue):
                self.start(True, False)
                ack = post("ack", "嗯。", expires_at=2)
                self.append(ack)
                edit = self.append(post("relative", cue))
                relative = cue in ("我撤回上一句。", "我说错了，我买了绿茶。")
                self.assertEqual(edit.expires_at, 2 if relative else 31)
                self.assertEqual(self.revisions(), [[1, 2]])
                if change == "expire":
                    self.now = 2
                elif change == "replace":
                    self.append(dict(ack, text="好。", version=2))
                elif change == "withdraw":
                    self.assertIsNone(self.append(dict(ref(ack), version=2, withdrawn=True)))
                self.restart()
                parent = "relative"
                for key in ("middle", "leaf"):
                    row = post(key, "好的。", reply_to=[parent, 1])
                    if relative and change != "live":
                        self.blocked(row)
                    else:
                        root = self.append(row)
                        self.assertTrue(self.session.snapshot(root)["authorized"])
                        self.assertEqual(root.expires_at, 2 if relative else self.now + 30)
                    self.restart()
                    parent = key
                self.query(keep=True)
