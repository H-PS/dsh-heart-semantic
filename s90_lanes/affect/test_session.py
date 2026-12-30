"""Synthetic ordered deliveries through the real report consumer."""
import json
from threading import Event, Thread
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, shadow
from . import LivingSession
from .test_api import example, observed, phase, turn


def session(**kw):
    opts = dict(scope="thread", self_speaker="user", agent="voice", zone="UTC")
    opts.update(kw)
    return LivingSession(**opts)


def project(live, rows, activities, now=5400):
    return live.begin(rows, activities=activities, now_utc=now)


class LiveCases(TestCase):
    def test_once_per_turn_and_per_normalized_pair(self):
        live, msgs, journal = session(), example(), [observed()]
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            original = project(live, msgs[:1], journal)
            self.assertTrue(original["pas"]["living"])
            for _ in range(30):
                self.assertIsNone(project(live, [msgs[0]] * 2, journal * 2))
            journal.append(observed(2, life="　整理好了旧画册！", impact=-.25))
            self.assertIsNone(project(live, msgs[:1], journal))
            self.assertIsNone(project(live, msgs, journal)["pas"]["living"])
            self.assertEqual(run.call_count, 2)
            changed = observed(3, mood="反而轻松多了。")
            journal.append(changed)
            msgs.append(turn("three", " 你好 🍊\n"))
            out = project(live, msgs, journal)
            self.assertEqual(run.call_count, 3)
        self.assertEqual(out["pas"]["current"]["text"], msgs[-1]["text"])
        self.assertEqual(out["pas"]["living"]["source"]["version"], 3)
        self.assertEqual(out, json.loads(json.dumps(out, allow_nan=False)))
        with self.assertRaises(TypeError):
            out["pas"]["living"]["source"]["id"] = "edited"

    def test_older_versions_and_revocations_are_not_replayed(self):
        live, msgs, prior = session(), example(), observed()
        gone = [prior, phase("withdrawn", 2)]
        project(live, msgs[:1], [prior])
        with patch.object(shadow, "analyze_dialogue") as run:
            self.assertIsNone(project(live, msgs[:1], gone))
            for invalid in ([], [prior], [dict(prior, mood="篡改"), gone[1]]):
                with self.assertRaises(ContractError):
                    project(live, msgs, invalid)
            run.assert_not_called()
        self.assertIsNone(project(live, msgs, [*gone, prior])["pas"]["living"])
        with self.assertRaises(ContractError):
            project(live, msgs, gone, now=5399)
        with self.assertRaises(ContractError):
            project(live, msgs[:1], gone)

    def test_guard_identity_grant_and_quote_separation(self):
        with self.assertRaises(ContractError):
            session(agent="user")
        live, journal = session(), [observed()]
        other = dict(turn("a", "我买了咖啡。", allow_context=True), speaker="other")
        rows = [other]
        self.assertIsNone(project(live, rows, journal))
        rows.append(turn("b", "我害怕了。", reply_to=["a", 1]))
        denied = project(live, rows, journal)
        self.assertFalse(denied["authorized"])
        self.assertIsNone(denied["pas"]["living"])
        rows.append(turn("c", "我害怕了。", allow_context=True))
        for field in ("scope", "agent", "audience"):
            with self.assertRaises(ContractError):
                project(live, rows, [observed(**{field: "other"})])
        out = project(live, rows, journal)
        self.assertTrue(out["pas"]["living"])
        self.assertIsNone(out["sources"][0])
        rows.append(turn("d", "这是她的留言。"))
        credited = project(live, rows, journal)
        self.assertFalse(credited["consumer_views"]["emotion"]["self_reports"])
        self.assertFalse(credited["consumer_views"]["life"]["events"])
        self.assertIsNone(credited["pas"]["living"])

    def test_credit_veto_survives_mood_assembly(self):
        rows = [turn(str(i), text, allow_context=True)
                for i, text in enumerate(("我买了咖啡。", "这是她的留言。", "我喝了咖啡。"))]
        live = session()
        project(live, rows[:1], [])
        project(live, rows[:2], [])
        out = project(live, rows, [observed()])
        self.assertTrue(out["pas"]["living"])
        self.assertTrue(out["report_links"])
        self.assertEqual(out["pas"]["context"], [])
        self.assertTrue(all(frame["predicate"][0] != 0 for frame in out["consumer_views"]["life"]["events"]))

    def test_genuine_freshness_and_low_budget_do_not_consume_a_pair(self):
        live, rows, journal = session(budget_utf16=17), example(), [observed()]
        rows[0]["text"] = observed()["mood"]
        self.assertIsNone(project(live, rows[:1], journal)["pas"]["living"])
        self.assertEqual(project(live, rows, journal)["pas"]["used_utf16"], 17)
        for field, value in (("world", "fiction"), ("expires_at", 0)):
            live = session()
            invalid = dict(rows[0], **{field: value})
            self.assertIsNone(project(live, [invalid], journal)["pas"]["living"])
            self.assertTrue(project(live, [invalid, rows[1]], journal)["pas"]["living"])

    def test_valid_life_revocation_survives_invalid_message(self):
        live, rows = session(), example()
        gone = [observed(), phase("withdrawn", 2)]
        project(live, rows[:1], [observed()])
        with self.assertRaises(ContractError):
            project(live, [rows[0], dict(rows[1], version=2)], gone)
        with self.assertRaises(ContractError):
            project(live, rows, [observed()])
        self.assertIsNone(project(live, rows, gone)["pas"]["living"])

    def test_changes_during_inference_preserved_even_after_failure(self):
        real = shadow.analyze_dialogue
        for fails in (True, False):
            live, rows, receipts = session(), example()[:1], [observed()]

            def change(*args, **kw):
                receipts.append(phase("withdrawn", 2))
                if fails:
                    raise RuntimeError("cancelled")
                return real(*args, **kw)

            with patch.object(shadow, "analyze_dialogue", side_effect=change), self.assertRaises(ContractError):
                project(live, rows, receipts)
            with self.assertRaises(ContractError):
                project(live, rows, [observed()])
            self.assertIsNone(project(live, rows, receipts)["pas"]["living"])

    def test_message_withdrawal_and_expiry_while_packing(self):
        from . import session as module
        real = module._assemble
        for revoke in (False, True):
            rows, live, now = [dict(example()[0], expires_at=5)], session(), [4]

            def advance(*args):
                if revoke:
                    rows.append(dict(id="one", scope="thread", speaker="user", withdrawn=True, version=2))
                else:
                    now[0] += 1
                return real(*args)

            with patch.object(module, "_assemble", side_effect=advance), \
                 patch.object(association, "monotonic", side_effect=lambda: now[0]):
                with self.assertRaises(ContractError):
                    project(live, rows, [observed()])
                if revoke:
                    with self.assertRaises(ContractError):
                        project(live, rows[:1], [observed()])
                    self.assertIsNone(project(live, rows, [observed()]))
                else:
                    self.assertIsNone(project(live, rows, [observed()])["pas"]["living"])

    def test_concurrent_begin_cannot_publish_twice(self):
        real = shadow.analyze_dialogue
        live, rows, journal = session(), example()[:1], [observed()]
        ready, done, outputs = Event(), Event(), []

        def slow(*args, **kw):
            ready.set()
            if not done.wait(timeout=3):
                raise RuntimeError("timed out waiting for competing begin")
            return real(*args, **kw)

        worker = Thread(target=lambda: outputs.append(project(live, rows, journal)))
        with patch.object(shadow, "analyze_dialogue", side_effect=slow) as run:
            worker.start()
            try:
                self.assertTrue(ready.wait(timeout=3))
                with self.assertRaises(ContractError):
                    project(live, rows, journal)
            finally:
                done.set()
                worker.join(timeout=3)
            run.assert_called_once()
        self.assertEqual(len(outputs), 1)
        self.assertTrue(outputs[0]["pas"]["living"])
        self.assertIsNone(project(live, rows, journal))
