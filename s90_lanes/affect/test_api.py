"""Original synthetic Life receipts with real shadow inference."""
from copy import deepcopy
from datetime import datetime
import json
import unittest
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import shadow

from .api import build_living_shadow


def turn(key, text, **kw):
    return dict(scope="thread", speaker="user", id=key, version=1, text=text, **kw)


def phase(name, version, at=3600):
    return dict(scope="thread", agent="voice", audience="user", id="a", version=version,
                phase=name, at_utc=at)


def observed(version=1, **kw):
    record = dict(phase("completed", version), life="整理好了旧画册。", mood="🍂有点怀念以前。",
                  impact=0.75, origin="life.experienced", allow_context=True)
    record.update(kw)
    return record


def example():
    return [turn("one", "我买了咖啡。", allow_context=True), turn("two", " 🎈我喜欢咖啡。\n")]


def preview(*activities, messages=None, **kw):
    opts = dict(agent="voice", self_speaker="user", scope="thread", zone="UTC",
                now_utc=5400, mode="candidate")
    opts.update(kw)
    return build_living_shadow(example() if messages is None else messages,
                               activities=list(activities), **opts)


def pair(*activities, **kw):
    return preview(*activities, **kw)["pas"]["living"]


class Assembly(unittest.TestCase):
    def test_real_shadow_retained_one_decode_no_forward_of_receipt(self):
        for mode in ("baseline", "candidate"):
            rows, item = example(), observed()
            before = deepcopy((rows, item))
            reference = shadow.build_shadow(rows, scope="thread", self_speaker="user", mode=mode)
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as call:
                status = preview(item, messages=rows, mode=mode)
            call.assert_called_once()
            self.assertEqual([r["text"] for r in call.call_args.args[0]], [r["text"] for r in rows])
            self.assertEqual(before, (rows, item))
            for field in ("consumer_views", "pco", "association", "sources"):
                self.assertEqual(reference[field], status[field])
            pas = status["pas"]
            self.assertEqual(pas["context"], reference["pas"]["context"])
            self.assertEqual(pas["current"]["text"], rows[-1]["text"])
            self.assertEqual(pas["living"]["life"], item["life"])
            self.assertEqual(pas["living"]["mood"], item["mood"])
            self.assertEqual(pas["living"]["source"]["agent"], "voice")
            self.assertEqual(status, json.loads(json.dumps(status, allow_nan=False)))
            with self.assertRaises(TypeError):
                pas["living"]["source"]["version"] = 0
            item["life"] = "外部改动"
            self.assertNotEqual(item["life"], pas["living"]["life"])

    def test_no_mood_inferred_from_human_or_generated_chat(self):
        status = preview()
        self.assertTrue(status["consumer_views"]["emotion"]["self_reports"])
        self.assertTrue(status["consumer_views"]["life"]["events"])
        self.assertIsNone(status["pas"]["living"])
        rows = [dict(example()[0], speaker="voice"), example()[-1]]
        self.assertIsNone(pair(messages=rows))
        for origin in ("user", "plan", "generated", "model", "tool", "reported"):
            with self.assertRaises(ContractError):
                pair(observed(origin=origin))

    def test_transition_to_completed_only(self):
        steps = [phase("planned", 1), phase("started", 2), phase("paused", 3), phase("started", 4)]
        for i in range(1, len(steps) + 1):
            self.assertIsNone(pair(*steps[:i]))
        self.assertIsNone(pair(*steps, phase("cancelled", 5)))
        self.assertEqual(pair(*steps, observed(5))["source"]["version"], 5)
        for invalid in ([*steps[:1], observed(2)], [*steps[:3], observed(4)],
                        [*steps, phase("cancelled", 5), observed(6)], [phase("started", 1, 4000), observed(2)],
                        [observed(), phase("withdrawn", 2), observed(3)]):
            with self.assertRaises(ContractError):
                pair(*invalid)

    def test_latest_version_no_restoration_or_refresh(self):
        old = observed(id="old", at_utc=3500, mood="有点紧张。", impact=-0.5)
        correction = observed(2, mood="终于安定下来了。", impact=0.5)
        expected = pair(old, observed(), correction)
        self.assertEqual(expected, pair(observed(), correction, old, observed()))
        self.assertEqual(expected["valence"], 0.25)
        self.assertEqual(expected["mood"], correction["mood"])
        for last in (phase("withdrawn", 2), observed(2, allow_context=False), observed(2, impact=0)):
            self.assertIsNone(pair(old, observed(), last, observed()))
        self.assertIsNone(pair(old, observed(), observed(id="other")))
        with self.assertRaises(ContractError):
            pair(observed(), observed(2, at_utc=3601))

    def test_elapsed_time_negative_impact_and_duplicate_suppression(self):
        item = observed(impact=-1)
        self.assertEqual(pair(item, now_utc=3600)["valence"], -1)
        self.assertEqual(pair(item)["valence"], -0.5)
        self.assertEqual(pair(*[item] * 256), pair(item))
        self.assertIsNone(pair(item, now_utc=7200))
        with self.assertRaises(ContractError):
            pair(*[item] * 257)

    def test_timezone_date_and_dst_fold(self):
        def utc(value):
            return int(datetime.fromisoformat(value + "+00:00").timestamp())

        near = observed(at_utc=utc("2025-01-02T15:59"))
        now = utc("2025-01-02T16:01")
        self.assertIsNone(pair(near, zone="Asia/Shanghai", now_utc=now))
        self.assertTrue(pair(near, zone="UTC", now_utc=now))
        # The local time goes from 01:55 EDT to 01:25 EST, 30 min later.
        fold = observed(at_utc=utc("2025-11-02T05:55"))
        self.assertEqual(pair(fold, zone="America/New_York",
                              now_utc=utc("2025-11-02T06:25"))["valence"], .375)
        for zone in ("", "invalid-zone", "../elsewhere"):
            with self.assertRaises(ContractError):
                pair(fold, zone=zone)

    def test_atomic_budget_reserves_existing_recall_and_utf16(self):
        item = observed()
        size = sum(utf16_length(item[k]) for k in ("life", "mood"))
        previous = utf16_length(example()[0]["text"])
        for budget in (0, previous, previous + size - 1, previous + size):
            pas = preview(item, budget_utf16=budget)["pas"]
            self.assertEqual(pas["current"]["text"], example()[-1]["text"])
            self.assertEqual(bool(pas["context"]), budget >= previous)
            self.assertEqual(bool(pas["living"]), budget >= previous + size)
            self.assertEqual(pas["used_utf16"], previous * bool(pas["context"]) + size * bool(pas["living"]))

    def test_duplicate_material_suppresses_entire_pair(self):
        for value in ("我买了咖啡!", "🎈我喜欢咖啡。", observed()["mood"], "。。。"):
            self.assertIsNone(pair(observed(life=value)))

    def test_visibility_and_fallback(self):
        for changed in (dict(world="fiction"), dict(world="unknown"), dict(speaker="other"),
                        dict(expires_at=0), dict(text="> 引用"), dict(reply_to=["one", 1])):
            messages = [dict(example()[0], allow_context=False), dict(example()[-1], **changed)]
            status = preview(observed(), messages=messages)
            self.assertFalse(status["authorized"])
            self.assertIsNone(status["pas"]["living"])
            self.assertEqual(status["pas"]["current"]["text"], messages[-1]["text"])
        with patch("s90_lanes.joint.api.decode", side_effect=ValueError):
            status = preview(observed())
        self.assertFalse(status["healthy"])
        self.assertIsNone(status["pas"]["living"])

    def test_reject_cross_binding_or_invalid_before_decoding(self):
        with patch.object(shadow, "analyze_dialogue") as run:
            for invalid in (dict(scope="other"), dict(agent="user"), dict(audience="else"),
                            dict(version=2), dict(version=True), dict(impact=True), dict(mood=""),
                            dict(impact=float("nan")), dict(impact=float("inf")), dict(impact=-2),
                            dict(at_utc=5401), dict(at_utc=False), dict(life="\ud800"), dict(allow_context=1),
                            dict(extra="marker"), dict(phase="planned")):
                with self.assertRaises(ContractError):
                    pair(observed(**invalid))
            with self.assertRaises(ContractError):
                pair(agent="user")
            with self.assertRaises(ContractError):
                pair(observed(), observed(mood="冲突"))
            run.assert_not_called()

    def test_race_lost_versions_expiry_and_withdrawals(self):
        actual = shadow.analyze_dialogue
        for mutate in (lambda m, a: a.append(phase("withdrawn", 2)),
                       lambda m, a: a[0].update(allow_context=False),
                       lambda m, a: m[0].update(allow_context=False),
                       lambda m, a: m.append(dict(m[-1], version=2))):
            rows, activities = example(), [observed()]

            def decode(*args, **kw):
                mutate(rows, activities)
                return actual(*args, **kw)

            with patch.object(shadow, "analyze_dialogue", side_effect=decode), self.assertRaises(ContractError):
                build_living_shadow(rows, activities=activities, scope="thread", agent="voice",
                                    self_speaker="user", zone="UTC", now_utc=5400)
        rows = example()
        rows[0]["expires_at"] = 1e14
        with patch("s90_lanes.affect.api.monotonic", side_effect=[0, 1e14]), self.assertRaises(ContractError):
            preview(observed(), messages=rows)
