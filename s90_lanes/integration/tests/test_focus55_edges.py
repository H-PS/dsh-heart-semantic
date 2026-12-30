"""Durable decisions when the last 50 active versions shrink and grow again."""
import json
from unittest import TestCase
from unittest.mock import patch

from scripts.verify_focus49 import OWNER, SCOPE, post, read, ref
from s90_lanes.integration import focus_host, shadow
from s90_lanes.integration.tests.test_focus50_host import Store


class ReturningAncestorTests(TestCase):
    def append(self, row):
        self.rows.append(row)
        root = self.stream.begin(self.rows)
        self.assertIs(self.stream.begin(self.rows), root)
        self.assertEqual(self.store.writes, len(self.rows))
        return root

    def restart(self):
        self.stream = focus_host.resume(prefix=self.rows, **self.opts, **self.store.options())
        self.assertIsNone(self.stream.begin(self.rows))

    def revisions(self):
        return json.loads(self.store.latest)["revisions"]

    def open_branch(self, text, *, direct, intent=False, gaps=48):
        self.rows = []
        self.store = Store()
        self.opts = dict(scope=SCOPE, self_speaker=OWNER, clock=lambda: 1, publish=self.store.save)
        self.stream = focus_host.create(**self.opts)
        self.append(post("parent", "嗯。"))
        for i in range(gaps):
            self.assertIsNone(self.append(post(f"gap{i}", "好。", speaker="peer")))
        # The first child was authorized while the parent was still visible.
        self.coffee = post("coffee", "我订了咖啡。", True, reply_to=["parent", 1])
        root = self.append(self.coffee)
        self.assertTrue(self.stream.snapshot(root)["authorized"])
        link = dict(reply_to=["parent", 1]) if direct else {}
        self.branch = post("branch", text, intent, **link)
        root = self.append(self.branch)
        if direct and gaps == 48:
            self.assertIsNone(root)
        else:
            self.assertEqual(self.stream.snapshot(root)["pas"]["current"]["text"], text)
        if gaps == 48:
            self.assertEqual(self.revisions(), [])
        self.restart()
        # No message, permission or revision of either child changed. Removing
        # unrelated traffic brings the common ancestor back into view.
        for gap in self.rows[1:5]:
            self.assertIsNone(self.append(dict(ref(gap), version=2, withdrawn=True)))
        self.restart()

    def query(self, expected, revisions, *, excluded=None, coffee_only=False):
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            root = self.append(post("query", " 🐝我喝了咖啡。\n"))
        if self.stream.claim_recall(root):
            refs = [ref(row) for row in self.rows if row.get("long_term_intent")]
            self.stream.merge(root, [ref(self.coffee)] if coffee_only else refs)
        self.assertEqual(read(self.stream, root, self.rows), dict(pco=expected, pas=["coffee.1"] if coffee_only else expected))
        self.assertEqual(self.revisions(), revisions)
        if excluded:
            self.assertNotIn(excluded, [r["text"] for r in run.call_args.args[0]])

    def test_reappearing_parent_cannot_grant_an_unpublished_reply_or_edit(self):
        for text, intent in (("我买了咖啡。", True), ("我取消咖啡。", False)):
            with self.subTest(text=text):
                self.open_branch(text, direct=True, intent=intent)
                self.query(["coffee.1"], [], excluded=text)

    def test_a_missing_ordinal_cannot_bind_later_when_the_parent_reenters(self):
        for text in ("我撤回上一句。", "我说错了，我买了绿茶。"):
            with self.subTest(text=text):
                self.open_branch(text, direct=False)
                self.query(["coffee.1"], [], excluded=text)

    def test_descendants_stay_closed_and_new_sibling_keeps_its_own_grant(self):
        for direct in (True, False):
            with self.subTest(direct=direct):
                self.open_branch("嗯嗯。" if direct else "我撤回上一句。", direct=direct)
                with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                    self.assertIsNone(self.append(post("leaf", "我取消咖啡。", reply_to=["branch", 1])))
                self.restart()
                root = self.append(post("fresh", "我买了咖啡。", True, reply_to=["parent", 1]))
                self.assertTrue(self.stream.snapshot(root)["authorized"])
                self.query(["coffee.1", "fresh.1"], [], excluded=self.branch["text"], coffee_only=True)

    def test_explicit_new_version_can_confirm_after_reentry(self):
        self.open_branch("我取消咖啡。", direct=True)
        root = self.append(dict(self.branch, version=2))
        self.assertTrue(self.stream.snapshot(root)["authorized"])
        self.restart()
        self.query([], [[49, 55]])

    def test_confirmed_edits_and_negated_controls_still_work(self):
        for direct, cue in ((True, "我取消咖啡。"), (False, "我撤回上一句。")):
            with self.subTest(direct=direct):
                self.open_branch(cue, direct=direct, gaps=47)
                self.query([], [[48, 49]])
        self.open_branch("我没有撤回上一句。", direct=False)
        root = self.append(post("leaf", "我买了咖啡。", True, reply_to=["branch", 1]))
        self.assertTrue(self.stream.snapshot(root)["authorized"])
        self.query(["coffee.1", "leaf.1"], [], coffee_only=True)
