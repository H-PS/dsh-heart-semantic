"""Synthetic local Life deliveries. Only predicate proposals use the bundled lexical fixture."""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import shadow
from s90_lanes.personality import PersonalitySession
from s90_lanes.test_relationship import approve, load, receipt, source

from .contrast import lexical_fixture
from .test_api import observed, phase
from .test_pas import project, rows, session


def utc(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


def step(key, name, version, at):
    return dict(phase(name, version, at), id=key)


class TimelineDelivery(TestCase):
    def setUp(self):
        self.enterContext(lexical_fixture())
        self.trials = []

        def count(payload):
            self.trials.append(json.loads(payload))
            return len(payload)

        self.count = count
        self.live = session(count_tokens=count)

    def test_pause_displaces_old_completion_even_after_cancellation(self):
        old = observed()
        start = step("b", "started", 1, 4000)
        pause = step("b", "paused", 2, 4300)
        for later in ([start], [start, pause], [start, pause, step("b", "cancelled", 3, 4400)]):
            # Delayed delivery of a real completion is not evidence of a new one.
            out = project(session(), rows("你好。"), activities=[*later, old])
            self.assertTrue(out["healthy"])
            self.assertIsNone(out["pas"]["living"])
        resumed = step("b", "started", 3, 4600)
        done = observed(4, id="b", at_utc=5000, life="整理完书架了。", mood="心里踏实了。")
        journal = [old, start, pause, resumed, done]
        out = project(self.live, rows("你好。"), activities=journal)
        self.assertEqual(out["pas"]["living"]["source"]["id"], "b")
        self.assertEqual(self.trials[-1]["context"], [dict(life=done["life"], mood=done["mood"])])

    def test_future_plan_never_advances_on_time_alone(self):
        planned = phase("planned", 1, 6000)
        journal = [planned]
        messages = rows("下午好。", "晚上好。", "你好。")
        for end, now in enumerate((5400, 6000, 6001), 1):
            out = project(self.live, messages[:end], activities=journal, now=now)
            self.assertTrue(out["healthy"])
            self.assertIsNone(out["pas"]["living"])
            self.assertEqual(self.trials[-1]["context"], [])
        with self.assertRaises(ContractError):
            project(self.live, messages, activities=[planned, observed(2, at_utc=6000)], now=6001)

    def test_every_boundary_restarts_without_republishing_or_mixing_versions(self):
        journal = []
        messages = rows("我买了咖啡。", "明天呢？", "下午好。", "嗯。", "现在呢？",
                        "好。", "你今天做了什么？", "你好。", "晚安。")
        steps = [
            phase("planned", 1, 5410), phase("started", 2, 5410), phase("paused", 3, 5420),
            phase("started", 4, 5430), observed(5, at_utc=5440), None,
            observed(6, at_utc=5440, life="收好了照片。", mood="心里很平静。", impact=-.5),
            observed(7, at_utc=5440, allow_context=False), phase("withdrawn", 8, 5480),
        ]
        resumed = session()
        for i, change in enumerate(steps):
            now = 5400 + 10*i
            if change:
                journal.append(change)
            prefix = messages[:i+1]
            self.trials.clear()
            expected = project(self.live, prefix, activities=journal, now=now)
            self.assertEqual(project(resumed, prefix, activities=journal, now=now), expected)
            pas = expected["pas"]
            self.assertEqual(pas["packet"]["generation_calls"], 0)
            self.assertEqual(pas["current"]["text"], messages[i]["text"])
            if i == 0:
                self.assertTrue(expected["consumer_views"]["core"]["personal_evidence"])
            if i in (4, 6):
                self.assertEqual(pas["living"]["source"]["version"], change["version"])
                self.assertEqual(pas["living"]["source"]["at_utc"], 5440)
                self.assertEqual(self.trials[-1]["context"], [dict(life=change["life"], mood=change["mood"])])
                self.assertAlmostEqual(pas["living"]["valence"], change["impact"] * .5**((now-5440)/1800))
            else:
                self.assertIsNone(pas["living"])
                self.assertTrue(all(not t["context"] for t in self.trials))
            state = resumed._checkpoint()
            resumed = session()
            with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                resumed._resume(state, messages=prefix, activities=journal, profiles=[],
                                now=now, budget_utf16=256)
                self.assertIsNone(project(resumed, prefix, activities=journal, now=now))

    def test_life_only_before_first_turn_pins_revocation(self):
        journal = [observed(), phase("withdrawn", 2, 5400)]
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            self.assertIsNone(project(self.live, [], activities=journal))
            with self.assertRaises(ContractError):
                project(self.live, [], activities=journal[:1])
        self.assertFalse(self.trials)
        out = project(self.live, rows("你好。"), activities=journal)
        self.assertIsNone(out["pas"]["living"])
        with self.assertRaises(ContractError):
            project(self.live, [], activities=journal)

    def test_midnight_fold_does_not_revive_a_mood(self):
        # Newfoundland crossed midnight at 02:30 UTC then fell back at 02:31.
        zone = "America/St_Johns"
        before = utc("2009-11-01T02:29")
        for at, now, fresh in ((before, before + 60, False), (before, before + 120, False),
                               (before + 120, before + 121, True)):
            out = project(session(zone=zone), rows("晚上好。"), now=now,
                          activities=[observed(at_utc=at)])
            self.assertEqual(bool(out["pas"]["living"]), fresh)

    def test_time_scope_checked_before_counter_without_spending_a_pair(self):
        for question in ("  🎈你昨天做了什么？\n", "你明天有什么计划？"):
            live = session(count_tokens=self.count)
            messages = rows(question, "你今天做了什么？")
            journal = [observed()]
            before = deepcopy((messages, journal))
            self.trials.clear()
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                out = project(live, messages[:1], activities=journal)
                self.assertTrue(out["consumer_views"]["core"]["events"])
                self.assertIsNone(out["pas"]["living"])
                self.assertEqual(self.trials, [dict(context=[], messages=[dict(role="user", content=question)])])
                out = project(live, messages, activities=journal)
                self.assertEqual(decode.call_count, 2)
            self.assertEqual(out["pas"]["living"]["life"], journal[0]["life"])
            self.assertEqual((messages, journal), before)

    def test_eventless_followup_cannot_move_present_to_another_day(self):
        for text in ("昨天呢？", "  🎈你明天呢？\n", "下周呢？", "你昨天怎么样？"):
            messages = rows(text)
            self.trials.clear()
            out = project(session(count_tokens=self.count), messages, activities=[observed()])
            self.assertTrue(out["healthy"])
            self.assertIsNone(out["pas"]["living"])
            self.assertEqual(self.trials, [dict(context=[], messages=[dict(role="user", content=text)])])
        for text in ("今天呢？", "刚刚呢？", "你刚刚在做什么？", "我买了明天的门票。"):
            self.assertIsNotNone(project(session(), rows(text), activities=[observed()])["pas"]["living"])

    def test_calendar_date_stays_in_memory_while_relative_time_is_removed(self):
        messages = rows("我八月二日买了咖啡。", "我昨天买了咖啡。", "我喝了咖啡。")
        for n in (1, 2):
            project(self.live, messages[:n], now=86399)
        self.trials.clear()
        out = project(self.live, messages, now=86401)
        self.assertEqual(self.trials[-1]["context"], [{"memory": messages[0]["text"]}])
        self.assertTrue(all(messages[1]["text"] not in str(t["context"]) for t in self.trials))
        self.assertEqual(out["pas"]["used_utf16"], utf16_length(messages[0]["text"]))
        self.assertEqual([link["earlier"][0] for link in out["association"]], [0])

    def test_undated_message_history_cannot_rebase_yesterday(self):
        messages = rows("我昨天买了咖啡。", "我喝了咖啡。")
        project(self.live, messages[:1], now=86399)
        self.trials.clear()
        out = project(self.live, messages, now=86401)
        self.assertTrue(out["consumer_views"]["core"]["personal_evidence"])
        self.assertFalse(out["pas"]["context"] or out["association"])
        self.assertTrue(all(not trial["context"] for trial in self.trials))

    def test_interruption_after_correction_keeps_latest_grant(self):
        journal = [observed(), observed(2, mood="刚才有些疲倦。")]
        messages = rows("早。")
        trials = []

        def withdraw(payload):
            trials.append(payload)
            if len(trials) == 1:
                journal.append(phase("withdrawn", 3, 5300))
            return len(payload)

        live = session(count_tokens=withdraw)
        with self.assertRaises(ContractError):
            project(live, messages, activities=journal)
        with self.assertRaises(ContractError):
            project(live, messages, activities=journal[:-1])
        out = project(live, messages, activities=journal)
        self.assertIsNone(out["pas"]["living"])
        self.assertEqual([json.loads(t)["context"] for t in trials], [[], []])
        self.assertFalse(live.timeline(activities=journal, now_utc=5400)["historical"])

    def test_approved_relationship_and_voice_are_independent_of_pause(self):
        book = load(source(1), approve(2, 1))
        live = session(scope=book.scope, count_tokens=self.count)
        messages = [dict(m, scope=book.scope) for m in rows("今天呢？", " 🎐我喜欢海风。\n")]
        journal = [dict(r, scope=book.scope) for r in
                   (observed(at_utc=1), step("b", "started", 1, 1), step("b", "paused", 2, 2))]
        first = project(live, messages[:1], activities=journal, profiles=book.host_profiles(now_utc=2), now=2)
        self.assertIsNone(first["pas"]["living"])
        self.assertEqual(self.trials[-1]["context"], [{"relationship": "住在同楼"}])
        book.append(receipt(3, "revoke", review=2), now_utc=3)
        self.trials.clear()
        out = project(live, messages, activities=journal, profiles=book.host_profiles(now_utc=3), now=3)
        voice = out["pas"]["affect"]
        self.assertEqual(voice["status"], "packed")
        self.assertEqual(voice["evidence"]["source"], out["sources"][-1])
        self.assertEqual(self.trials[-1]["context"], [{"inner_voice": voice["text"]}])
        self.assertTrue(all(set(g) == {"inner_voice"} for t in self.trials for g in t["context"]))
        self.assertEqual(out["pas"]["packet"]["generation_calls"], 0)

    def test_personality_checkpoint_pins_life_and_preserves_expression(self):
        binding = dict(scope="thread", agent="voice", audience="user", edition="local", revision=1)
        settings = dict(zone="UTC", tokenizer="characters", count_tokens=self.count, budget_tokens=512)
        style = dict(occasion="chat", tone="plain", length="brief", expression="说话简短些。", default=True)
        publication = dict(binding, origin="personality.published", basis="自然随和。", at_utc=0,
                           expires_utc=8000, styles=[style])
        live = PersonalitySession(scope="thread", agent="voice", audience="user", publication=publication,
                                  **settings)
        messages = rows("你好。", "你今天做了什么？", "晚安。")
        decisions = [dict(binding, action="turn", seq=i, at_utc=5399+i, expires_utc=7500,
                          occasion="chat", tone=None, length=None, id=m["id"], version=1)
                     for i, m in enumerate(messages, 1)]
        journal = [observed(), step("later", "planned", 1, 7000)]

        def inputs(n):
            return dict(messages=messages[:n], activities=journal, decisions=decisions[:n], through=n,
                        now_utc=5399+n)

        first = live.begin(**inputs(1))
        self.assertIsNotNone(first["shadow"]["pas"]["living"])
        blob = live.checkpoint()
        self.assertNotIn(observed()["life"].encode(), blob)
        for n in (1, 2):
            with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                opts = dict(binding, **settings, **inputs(n), expected_sha256=sha256(blob).hexdigest())
                with self.assertRaises(ContractError):
                    PersonalitySession.restore(blob, **dict(opts, activities=journal[:-1]))
                resumed = PersonalitySession.restore(blob, **opts)
                self.assertIsNone(resumed.begin(**inputs(n)))
            expected = live.begin(**inputs(n + 1))
            self.assertEqual(expected, resumed.begin(**inputs(n + 1)))
            self.assertEqual(expected["selected"]["edition"], "local")
            pas = expected["shadow"]["pas"]
            self.assertIsNone(pas["living"])
            self.assertEqual(self.trials[-1]["context"], [{"personality": "自然随和。\n说话简短些。"}])
            if n == 1:
                journal.append(phase("withdrawn", 2, 5401))
                self.assertIsNone(live.begin(**inputs(2)))
                blob = live.checkpoint()


class ReceiptReplay(TestCase):
    """No predicate fixture, dialogue inference or counter needed for these checks."""

    def test_timeline_change_while_freezing_retires_the_prefix(self):
        from . import api

        live, journal = session(count_tokens=self.fail), [observed()]
        freeze = api._freeze

        def withdraw(projection):
            journal.append(phase("withdrawn", 2, 5300))
            return freeze(projection)

        with patch.object(api, "_freeze", side_effect=withdraw), self.assertRaises(ContractError):
            live.timeline(activities=journal, now_utc=5400)
        with self.assertRaises(ContractError):
            live.timeline(activities=journal[:-1], now_utc=5400)
        self.assertIsNone(live.timeline(activities=journal, now_utc=5400)["current"])

    def test_reschedule_pause_resume_correction_and_retirement(self):
        live = session(count_tokens=self.fail)
        journal = []
        steps = [
            (phase("planned", 1, 7100), 5400, "scheduled"),
            (phase("planned", 2, 5600), 5500, "scheduled"),
            (None, 5600, "planned"),
            (phase("started", 3, 5601), 5610, "started"),
            (phase("paused", 4, 5620), 5620, "paused"),
            (phase("started", 5, 5700), 5700, "started"),
            (observed(6, at_utc=5800), 5801, "current"),
            (observed(7, at_utc=5800, life="清点完画册了。"), 9399, "current"),
            (None, 9400, "historical"),
            (phase("withdrawn", 8, 9401), 9401, None),
        ]
        for row, now, expected in steps:
            if row:
                journal.append(row)
            with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                view = live.timeline(activities=journal, now_utc=now)
            actual = {k: view[k] for k in ("scheduled", "planned", "started", "paused", "current",
                                          "historical") if view[k]}
            self.assertEqual(set(actual), {expected} if expected else set())
            if expected:
                ref = actual[expected] if expected == "current" else actual[expected][0]
                self.assertEqual(ref["version"], len(journal))
                self.assertEqual(ref["at_utc"], journal[-1]["at_utc"])
                self.assertFalse({"life", "mood", "impact"} & ref.keys())
                with self.assertRaises(TypeError):
                    ref["version"] = 99
            restored = session(count_tokens=self.fail)
            restored._resume(live._checkpoint(), messages=[], activities=journal, profiles=[],
                             now=now, budget_utf16=256)
            self.assertEqual(restored.timeline(activities=[*journal, journal[0]], now_utc=now), view)
            live = restored
        with self.assertRaises(ContractError):
            live.timeline(activities=journal[:-1], now_utc=9500)

    def test_calendar_and_utc_elapsed_are_independent(self):
        at = utc("2025-01-02T15:59:59")
        journal = [observed(at_utc=at), step("later", "planned", 1, at+2)]
        live = session(zone="Asia/Shanghai")
        before = live.timeline(activities=journal, now_utc=at)
        self.assertEqual(before["current"]["local_date"], "2025-01-02")
        self.assertEqual(before["scheduled"][0]["local_date"], "2025-01-03")
        after = live.timeline(activities=journal, now_utc=at+1)
        self.assertIsNone(after["current"])
        self.assertEqual(after["historical"], [before["current"]])
        self.assertEqual(after["local_date"], "2025-01-03")
        with self.assertRaises(ContractError):
            live.timeline(activities=journal, now_utc=at)
        self.assertTrue(session().timeline(activities=journal, now_utc=at+1)["current"])
        for start in ("2025-03-09T06:55", "2025-11-02T05:55"):
            at = utc(start)
            live = session(zone="America/New_York")
            self.assertTrue(live.timeline(activities=[observed(at_utc=at)], now_utc=at+3599)["current"])
            self.assertIsNone(live.timeline(activities=[observed(at_utc=at)], now_utc=at+3600)["current"])

    def test_plan_cancellation_before_due_pins_prefix_through_bad_tail(self):
        for action in ("cancelled", "withdrawn"):
            live = session(count_tokens=self.fail)
            journal = [observed(), step("later", "planned", 1, 6000)]
            active = live.timeline(activities=journal, now_utc=5400)
            self.assertEqual(active["current"]["id"], "a")
            retired = [*journal, step("later", action, 2, 5500)]
            with self.assertRaises(ContractError):
                live.timeline(activities=[*retired, None], now_utc=5500)
            with self.assertRaises(ContractError):
                project(live, [], activities=journal, now=5500)
            result = live.timeline(activities=retired, now_utc=6100)
            self.assertFalse(result["planned"] or result["scheduled"])
            self.assertEqual(result["current"], active["current"])

    def test_ties_privacy_and_late_corrections_are_local_to_an_id(self):
        first = observed(id="old", at_utc=3400)
        for later in (phase("withdrawn", 2, 5100), observed(2, allow_context=False)):
            view = session().timeline(activities=[first, observed(), later, observed()], now_utc=5400)
            self.assertIsNone(view["current"])
            self.assertEqual([r["id"] for r in view["historical"]], ["old"])
        for other in (step("b", "started", 1, 3600), observed(id="b")):
            view = session().timeline(activities=[other, observed()], now_utc=5400)
            self.assertIsNone(view["current"])
        view = session().timeline(activities=[first, observed(), step("old", "withdrawn", 2, 5100)],
                                  now_utc=5400)
        self.assertEqual(view["current"]["id"], "a")
        self.assertEqual(view["historical"], [])

    def test_only_plain_bound_plans_can_have_future_time(self):
        plan = phase("planned", 1, 6000)
        for invalid in ([dict(plan, **{k: "other"})] for k in ("scope", "agent", "audience")):
            with self.assertRaises(ContractError):
                session().timeline(activities=invalid, now_utc=5400)
        for invalid in ([dict(plan, life="做完了。")], [dict(plan, at_utc=True)], [dict(plan, version=True)],
                        [plan, phase("started", 2, 5399)], [plan, phase("cancelled", 2, 5401)],
                        [phase("started", 1, 5401)], [observed(at_utc=5401)],
                        [observed(origin="generated")], [observed(), observed(2, at_utc=4300)],
                        [phase("started", 1), phase("paused", 2), observed(3)]):
            with self.assertRaises(ContractError):
                session().timeline(activities=invalid, now_utc=5400)
