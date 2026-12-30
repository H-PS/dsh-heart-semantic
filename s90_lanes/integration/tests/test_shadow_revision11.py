"""Synthetic journal, evidence and whole-material checks through the real facade."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import focus, shadow
from s90_lanes.integration.tests.test_focus import message, ref


OPTIONS = dict(scope="room", self_speaker="A", mode="candidate")


def material_cases():
    old = message("old", "我买了咖啡。", allow_context=True)
    current = message("now", "我喝了咖啡。")
    parent = message("parent", "我读了报纸。", allow_context=True)
    child = message("child", "嗯。", reply_to=["parent", 1], allow_context=True)
    for change in (dict(allow_context=False), dict(speaker="B"), dict(world="fiction"),
                   dict(world="unknown"), dict(expires_at=0)):
        branch = [dict(parent, **change), child]
        yield "lineage", [*branch, dict(old, reply_to=["child", 1]), current], False
        yield "lineage", [old, *branch, dict(current, reply_to=["child", 1])], False
    gap = [message(str(index), "嗯。") for index in range(48)]
    yield "eviction", [parent, dict(old, reply_to=["parent", 1]), *gap, current], False
    for text in ("我给小林买了咖啡。", "我买了咖啡。小林喝了红茶。", "我买了咖啡。小林。",
                 "我买了咖啡。我没喝茶。", "我买了咖啡。她说“我喝了红茶。”", "我买了咖啡；他没有"):
        yield "mixed", [dict(old, text=text), current], False
        yield "mixed", [dict(old, text="我带了咖啡。"), dict(current, text=text)], False
    for marker in ("\n> ", "\r> ", "\n   >", "\n＞ "):
        text = "我买了咖啡。" + marker + "我订了红茶。"
        yield "block", [dict(old, text=text), current], False
        yield "block", [dict(old, text="我带了咖啡。"), dict(current, text=text)], False
    for text in (" 我喝了咖啡！", "我喝了咖啡。\n", "我喝了咖啡！"):
        yield "duplicate", [dict(old, text=text), current], False
    for text in ("我买了咖啡。", "🎈我买了咖啡。", "我昨天买了咖啡。", "我买了咖啡。我喝了红茶。",
                 "我喜欢咖啡。", "我爱咖啡。"):
        yield "positive", [dict(old, text=text), current], True
    yield "positive", [old, dict(current, text=" 🎈我喜欢咖啡。\n")], True
    yield "positive", [parent, child, dict(old, reply_to=["child", 1]), current], True
    yield "positive", [old, parent, child, dict(current, reply_to=["child", 1])], True


class ShadowRevisionTests(unittest.TestCase):
    def test_permissions_precede_decoding_and_rebase_nested_utf16_evidence(self):
        old = message("history", "🎈我买了咖啡。", allow_context=True)
        hidden = message("hidden", "我看了电影。", allow_context=False)
        current = message("now", "🎈我没喝咖啡。")
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            result = shadow.build_shadow([hidden, old, current], **OPTIONS)
        run.assert_called_once()
        self.assertEqual([row["text"] for row in run.call_args.args[0]], [old["text"], current["text"]])
        events = result["consumer_views"]["core"]["events"]
        self.assertEqual({event["predicate"][0] for event in events}, {1, 2})
        event = next(event for event in events if event.get("negated"))
        self.assertEqual(event["attribution"]["evidence"]["negated"], [[2, 3, 4]])

    def test_decode_crossing_a_deadline_never_publishes_expired_views(self):
        old = message("old", "我买了咖啡。", allow_context=True, expires_at=2)
        current = message("now", "我喝了咖啡。")
        with patch.object(focus.association, "monotonic", side_effect=[1, 2]):
            result = shadow.build_shadow([old, current], **OPTIONS)
        self.assertFalse(result["healthy"])
        self.assertEqual(result["errors"], {"context": "expired"})
        self.assertFalse(result["pas"]["context"])
        self.assertEqual(result["pas"]["current"]["text"], current["text"])
        self.assertFalse(any(view["events"] for view in result["consumer_views"].values()))

    def test_materials_require_authorized_lineage_and_whole_utterances(self):
        for index, (group, rows, expected) in enumerate(material_cases()):
            with self.subTest(group=group, index=index):
                original = deepcopy(rows)
                out = shadow.build_shadow(rows, **OPTIONS)
                self.assertTrue(out["healthy"])
                self.assertEqual(rows, original)
                self.assertEqual(out["pas"]["current"], dict(speaker="A", text=rows[-1]["text"]))
                self.assertEqual(bool(out["association"]), expected)
                self.assertEqual(bool(out["pas"]["context"]), expected)
                if expected:
                    material, = out["pas"]["context"]
                    self.assertEqual(out["sources"][material["turn"]], dict(id="old", version=1, speaker="A"))
                    self.assertEqual(material["text"], next(row["text"] for row in rows if row["id"] == "old"))
                else:
                    self.assertEqual(out["pas"]["used_utf16"], 0)

    def test_independent_sibling_and_rebound_keep_original_version_and_spans(self):
        parent = message("parent", "我读了报纸。", speaker="B", allow_context=True)
        branch = message("branch", "我买了咖啡。", reply_to=["parent", 1], allow_context=True)
        sibling = message("safe", "🎈我订了咖啡。", allow_context=True)
        current = message("now", "我喝了咖啡。")
        rows = [parent, branch, sibling, current]
        result = shadow.build_shadow(rows, **OPTIONS)
        self.assertEqual(result["association"], [dict(now=[3, 3, 5], earlier=[2, 5, 7], basis="same_theme_text")])
        rebound = dict(branch, version=2, reply_to=["safe", 1])
        result = shadow.build_shadow([*rows[:-1], rebound, branch, current], **OPTIONS)
        self.assertEqual([result["sources"][item["turn"]]["version"] for item in result["pas"]["context"]], [2, 1])

    def test_pack_counts_distinct_whole_texts_with_exact_utf16_costs(self):
        rows = [message(str(index), text, allow_context=True) for index, text in enumerate(
            ("我买了咖啡。", "我订了咖啡。", "🎈🎈我带了咖啡。", " 我订了咖啡！ "))]
        rows.append(message("now", "我喝了咖啡。"))
        for budget, turns in ((0, []), (5, []), (6, [1]), (8, [3]), (12, [1, 0]), (14, [3, 0]),
                              (16, [3, 0]), (22, [2, 1, 0]), (24, [3, 2, 0])):
            with self.subTest(budget=budget):
                out = shadow.build_shadow(rows, budget_utf16=budget, **OPTIONS)
                context = out["pas"]["context"]
                self.assertEqual([item["turn"] for item in context], turns)
                self.assertEqual([link["earlier"][0] for link in out["association"]], turns)
                size = sum(utf16_length(rows[turn]["text"]) for turn in turns)
                self.assertEqual(out["pas"]["used_utf16"], size)
                self.assertLessEqual(size, budget)


class FocusRevisionTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.parent = message("parent", "我买了咖啡。", allow_context=True)
        self.child = message("child", "我订了咖啡。", reply_to=["parent", 1], allow_context=True)
        self.current = message("now", "我喝了咖啡。")
        self.rows = [self.parent, self.child, self.current]

    def session(self):
        return focus.FocusSession(clock=lambda: self.now, **OPTIONS)

    def test_invalidated_tail_is_a_control_append_not_a_rollback(self):
        stale = message("late", "我带了咖啡。", reply_to=["child", 1])
        for update in (dict(self.parent, version=2, text="我买了鲜花。"), ref("parent", 2, withdrawn=True)):
            for suffix in ([], [ref("now", 2, withdrawn=True)]):
                with self.subTest(update=update["id"], tombstones=len(suffix)):
                    session = self.session()
                    root = session.begin(self.rows)
                    self.assertTrue(session.claim_recall(root))
                    rows = [*self.rows, update, stale, *suffix]
                    with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                        with self.assertRaises(ContractError):
                            shadow.build_shadow(rows, **OPTIONS)
                        self.assertIsNone(session.begin(rows))
                        self.assertIsNone(session.begin(rows + [self.parent]))
                        run.assert_not_called()
                    self.assertFalse(session.merge(root, [ref("parent"), ref("child")]))
                    self.assertIsNone(session.snapshot(root))
                    with self.assertRaises(ContractError):
                        session.begin(self.rows)
                    new = session.begin([*rows, dict(self.current, id="next")])
                    self.assertFalse(session.claim_recall(new))
                    self.assertEqual(session.snapshot(new)["sources"][-1]["id"], "next")

    def test_control_append_supersedes_an_inflight_merge(self):
        session = self.session()
        root = session.begin(self.rows)
        self.assertTrue(session.claim_recall(root))
        pack = focus.association._pack

        def interleave(*args, **kwargs):
            result = pack(*args, **kwargs)
            rows = [*self.rows, ref("parent", 2, withdrawn=True),
                    message("late", "我带了咖啡。", reply_to=["child", 1])]
            self.assertIsNone(session.begin(rows))
            return result

        with patch.object(focus.association, "_pack", side_effect=interleave):
            self.assertFalse(session.merge(root, [ref("parent")]))
        self.assertIsNone(session.snapshot(root))

    def test_reply_root_expires_with_ancestor_before_during_or_after_decode(self):
        rows = [dict(self.parent, expires_at=2), self.child, dict(self.current, reply_to=["child", 1])]
        for step in ("before", "during", "after"):
            with self.subTest(step=step):
                session = self.session()
                self.now = 2 if step == "before" else 0
                decode = shadow.analyze_dialogue

                def advance(*args, **kwargs):
                    result = decode(*args, **kwargs)
                    if step == "during":
                        self.now = 2
                    return result

                with patch.object(shadow, "analyze_dialogue", side_effect=advance) as run:
                    root = session.begin(rows)
                self.assertEqual(run.call_count, int(step != "before"))
                if step == "after":
                    self.assertEqual(root.expires_at, 2)
                    self.assertTrue(session.claim_recall(root))
                    self.now = 2
                    self.assertFalse(session.merge(root, [ref("child")]))
                    self.assertIsNone(session.snapshot(root))
                else:
                    self.assertIsNone(root)
                self.assertIsNone(session.begin(rows))

    def test_callback_limit_propagates_only_down_its_versioned_branch(self):
        sibling = message("safe", "我带了咖啡。", allow_context=True)
        rows = [self.parent, self.child, sibling, self.current]
        for deadline in (0, 1):
            with self.subTest(deadline=deadline):
                self.now = 0
                session = self.session()
                root = session.begin(rows)
                self.assertTrue(session.claim_recall(root))
                self.assertTrue(session.merge(root, [ref("child"), ref("parent", expires_at=deadline),
                                                       ref("parent", expires_at=20), ref("safe"),
                                                       ref("safe", 2, expires_at=0)]))
                if deadline:
                    self.assertEqual(len(session.snapshot(root)["association"]), 3)
                self.now = deadline
                out = session.snapshot(root)
                self.assertEqual(out["pas"]["context"], [dict(turn=2, text=sibling["text"])])
                self.assertEqual(out["pas"]["used_utf16"], 6)
                self.assertEqual([link["earlier"][0] for link in out["association"]], [2])

    def test_block_quote_does_not_seed_focus_history_or_descendants(self):
        for group, rows, _ in material_cases():
            if group != "block":
                continue
            with self.subTest(text=rows[0]["text"], current=rows[-1]["text"]):
                session = self.session()
                child = dict(self.child, reply_to=["old", 1], long_term_intent=True)
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
                    root = session.begin([rows[0], child, rows[-1]])
                self.assertEqual(run.call_args.args[0], [dict(speaker="A", text=rows[-1]["text"])])
                self.assertFalse(session.claim_recall(root))
                out = session.snapshot(root)
                self.assertEqual(out["pco"]["intent_turns"], [])
                self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
