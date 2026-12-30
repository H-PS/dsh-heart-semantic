"""Synthetic, host-independent checks for the public focus consumption path."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Event
import unittest
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import focus, shadow


def ref(key, version=1, **fields):
    return dict({"id": key, "scope": "room", "speaker": "A", "version": version}, **fields)


def message(key, text, **fields):
    return dict(ref(key), text=text, **fields)


class FocusTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.old = message("a", "我买了咖啡。", allow_context=True)
        self.current = message("b", " 🎈我喝了咖啡。\n")
        self.rows = [self.old, self.current]
        self.session = self.make_session()

    def make_session(self, mode="candidate", **options):
        return focus.FocusSession(scope="room", self_speaker="A", clock=lambda: self.now,
                                  mode=mode, **options)

    def test_bad_append_is_atomic_even_while_waiting(self):
        s = self.session
        r = s.begin(self.rows)
        self.assertTrue(s.claim_recall(r))
        for bad in (dict(self.old, version=3), dict(self.old, version=2, speaker="B"),
                    ref("missing", 2, withdrawn=True), message("z", "好", reply_to=["a", 2])):
            with self.subTest(bad=bad):
                with self.assertRaises(ContractError):
                    s.begin([*self.rows, bad])
                self.assertIs(s.begin(self.rows), r)
        self.assertTrue(s.merge(r, [ref("a")]))

    def test_cancel_excludes_exact_version_and_reply_branch_until_rebound(self):
        s = self.session
        r = s.begin([self.old])
        self.assertTrue(s.cancel(r))
        self.assertFalse(s.cancel(r))
        self.assertIsNone(s.begin([self.old]))
        child = message("c", "我订了咖啡。", allow_context=True, reply_to=["a", 1])
        rows = [self.old, child, self.current]
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            r = s.begin(rows)
        self.assertEqual(decode.call_args.args[0], [dict(speaker="A", text=self.current["text"])])
        self.assertFalse(s.claim_recall(r))
        r = s.begin([*rows, dict(self.old, version=2), dict(self.current, id="new")])
        self.assertTrue(s.claim_recall(r))
        self.assertTrue(s.merge(r, [ref("a"), ref("a", 2), ref("c")]))
        v = s.snapshot(r)
        self.assertEqual([v["sources"][i["turn"]] for i in v["pas"]["context"]],
                         [dict(id="a", version=2, speaker="A")])

    def test_builder_failure_retries_only_unpublished_root_without_extending_ttl(self):
        s = self.session
        r = s.begin([self.old])
        with patch.object(focus, "_build", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            s.begin(self.rows)
        self.assertIsNone(s.snapshot(r))
        with self.assertRaises(ContractError):
            s.begin([self.old])
        self.now = 12
        retried = s.begin(self.rows)
        self.assertIsNotNone(retried)
        self.assertEqual(retried.expires_at, 30)
        self.assertTrue(s.claim_recall(retried))
        self.assertFalse(s.claim_recall(s.begin(self.rows)))

    def test_unrelated_expiry_does_not_kill_current_or_other_matches(self):
        s = self.session
        rows = [message("z", "我看了电影。", expires_at=1, allow_context=True), *self.rows]
        r = s.begin(rows)
        self.assertTrue(s.claim_recall(r))
        self.now = 1
        self.assertTrue(s.merge(r, [ref("a", expires_at=3), ref("a", expires_at=2)]))
        v = s.snapshot(r)
        self.assertIsNone(v["sources"][0])
        self.assertEqual(v["pas"]["context"], [dict(turn=1, text=self.old["text"])])
        self.now = 2
        v = s.snapshot(r)
        self.assertEqual(v["focus"]["events"][0]["predicate"], [2, 4, 5])
        self.assertEqual((v["pas"]["used_utf16"], v["association"]), (0, []))
        self.assertFalse(s.claim_recall(r))

    def test_expiry_propagates_down_reply_chain_without_dropping_sibling(self):
        s = self.session
        child = message("c", "我订了咖啡。", allow_context=True, reply_to=["a", 1])
        other = message("d", "我带了咖啡。", allow_context=True)
        rows = [dict(self.old, expires_at=2), child, other, self.current]
        r = s.begin(rows)
        self.assertTrue(s.claim_recall(r))
        self.assertTrue(s.merge(r, [ref("c"), ref("d")]))
        self.assertEqual(len(s.snapshot(r)["association"]), 2)
        self.now = 2
        v = s.snapshot(r)
        self.assertEqual(v["sources"][:2], [None, None])
        self.assertEqual(v["pas"]["context"], [dict(turn=2, text=other["text"])])
        self.assertEqual(v["pas"]["used_utf16"], 6)

    def test_host_coordinates_survive_authority_filter(self):
        s = self.session
        rows = [message("x", "同名", speaker="B"), self.old, message("y", "嗯。"), self.current]
        r = s.begin(rows)
        self.assertTrue(s.claim_recall(r))
        self.assertTrue(s.merge(r, [ref("a")]))
        v = s.snapshot(r)
        self.assertEqual(v["pco"]["current_turn"], 3)
        self.assertEqual(v["focus"]["events"][0]["predicate"], [3, 4, 5])
        self.assertEqual(v["association"], [dict(basis="same_theme_text",
                                                earlier=[1, 3, 5], now=[3, 6, 8])])
        self.assertEqual(v["pas"]["context"], [dict(turn=1, text=self.old["text"])])
        self.assertIsNone(v["sources"][0])
        self.assertIsNone(v["sources"][2])

    def test_deadline_crossed_inside_merge_cannot_publish(self):
        s = self.session
        r = s.begin(self.rows)
        self.assertTrue(s.claim_recall(r))
        pack = focus.association._pack

        def delayed(*args, **kwargs):
            result = pack(*args, **kwargs)
            self.now = r.expires_at
            return result

        with patch.object(focus.association, "_pack", side_effect=delayed):
            self.assertFalse(s.merge(r, [ref("a")]))
        self.assertIsNone(s.snapshot(r))
        self.assertIsNone(s.begin(self.rows))
