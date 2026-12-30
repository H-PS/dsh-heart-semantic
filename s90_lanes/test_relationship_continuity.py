"""Fresh synthetic relationship journals. Only the semantic preview is a fixture."""
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.affect import PasSession
from s90_lanes.test_relationship import approve, book, load, receipt, source


def observation(seq, excerpt="我们是攀岩搭档", **changes):
    # Neither the surrounding topic nor the private suffix is part of the grant.
    prefix = "🧗晚餐后，"
    fields = dict(claim="climb", episode="wall", text=prefix + excerpt + "。仅作笔记",
                  start=utf16_length(prefix), end=utf16_length(prefix + excerpt))
    return source(seq, **dict(fields, **changes))


class Turns:
    """Exercise real PasSession journals and packing with a fixed, history-free preview."""

    def __init__(self, live, *, budget=256):
        self.live = live
        self.messages = []
        self.trials = []

        def counter(payload):
            self.trials.append(payload)
            return len(payload)

        self.session = PasSession(scope=live.scope, self_speaker="user", agent="voice", zone="UTC",
                                  tokenizer="test-codepoints", count_tokens=counter,
                                  budget_tokens=512, budget_utf16=budget)
        self.budget = budget

    def ask(self, now, text):
        self.trials.clear()
        self.messages.append(dict(scope=self.live.scope, id=str(len(self.messages)), version=1,
                                  speaker="user", text=text))
        preview = dict(scope=self.live.scope, healthy=True, authorized=True, association=[],
                       sources=[dict(self.messages[-1])], consumer_views=dict(emotion=dict(self_reports=[], events=[]), core=dict(events=[], personal_evidence=[])),
                       pas=dict(current=dict(speaker="user", text=text), context=[],
                                used_utf16=0, budget_utf16=self.budget))
        with patch.object(self.session._living._reports, "_begin", return_value=preview) as project:
            result = self.session.begin(self.messages, activities=[], now_utc=now,
                                        profiles=self.live.host_profiles(now_utc=now))
            project.assert_called_once()
        return result["pas"]


class TestContinuity(TestCase):
    def turn(self, turns, now, text, expected=None):
        pas = turns.ask(now, text)
        packet = pas["packet"]
        context = [] if expected is None else [dict(relationship=expected)]
        self.assertEqual(json.loads(packet["request_json"]),
                         dict(messages=[dict(role="user", content=text)], context=context))
        self.assertEqual(packet["generation_calls"], 0)
        self.assertEqual(packet["counter_calls"], len(turns.trials))
        self.assertEqual(pas["used_utf16"], utf16_length(expected or ""))
        if expected is None:
            self.assertEqual(turns.trials, [packet["request_json"]])
            self.assertEqual(pas["profiles"], {})
        else:
            self.assertEqual(pas["profiles"], {"relationship": turns.live.host_profiles(now_utc=now)[-1]})
        return pas

    def test_detour_and_return_use_only_the_reviewed_span(self):
        live = load(observation(1))
        turns = Turns(live)
        self.turn(turns, 1, "我们是什么关系？")
        live.append(approve(2, 1), now_utc=2)
        self.turn(turns, 2, "下次攀岩去哪里？", "我们是攀岩搭档")
        for text in ("怎么修理电饭锅？", "我们一起做晚餐吧。", "能解释一下笔记格式吗？"):
            self.turn(turns, 3, text)
        self.turn(turns, 4, "又要攀岩了。", "我们是攀岩搭档")
        self.turn(turns, 5, "我们是什么关系？", "我们是攀岩搭档")
        self.assertEqual(len(live.host_profiles(now_utc=5)), 1)

    def test_whole_terms_follow_up_duplicate_and_budget(self):
        excerpt = "We are rowing partners"
        live = load(observation(1, excerpt), approve(2, 1))
        turns = Turns(live, budget=len(excerpt))
        self.turn(turns, 2, "今天呢？", excerpt)
        self.turn(turns, 3, "We are growing onions.")
        self.turn(turns, 4, "ＲＯＷＩＮＧ tomorrow?", excerpt)
        self.turn(turns, 5, "we are rowing partners!")
        self.turn(Turns(live, budget=len(excerpt) - 1), 6, "When is rowing?")

    def test_off_topic_turn_pins_alias_withdrawal_even_within_one_second(self):
        excerpt = "我们是皮划艇队友"
        copies = [observation(seq, excerpt, claim="paddle", episode="bay") for seq in (1, 2)]
        live = load(*copies, approve(3, 1))
        turns = Turns(live)
        self.turn(turns, 4, "皮划艇放在哪里？", excerpt)
        stale = live.host_profiles(now_utc=4)
        live.append(receipt(4, "withdraw", id="2", version=2), now_utc=4)
        self.turn(turns, 4, "水壶漏了怎么修？")

        # An empty off-topic packet alone would not prove PAS observed the withdrawal.
        turns.trials.clear()
        with self.assertRaisesRegex(ContractError, "incomplete profile journal"):
            turns.session.begin(turns.messages, activities=[], profiles=stale, now_utc=4)
        self.assertEqual(turns.trials, [])
        self.turn(turns, 4, "皮划艇找到了吗？")

    def test_correction_retires_aliases_and_links_exact_version_after_review(self):
        live = load(observation(1), observation(2), approve(3, 1))
        turns = Turns(live)
        self.turn(turns, 3, "攀岩呢？", "我们是攀岩搭档")
        correction = observation(4, "攀岩馆的🧗教练", id="2", version=2)
        live.append(correction, now_utc=4)
        self.turn(turns, 4, "明天攀岩吗？")
        self.assertTrue(live.host_profiles(now_utc=4)[-1]["withdrawn"])
        self.assertFalse(live.append(correction, now_utc=4))
        live.append(observation(5), now_utc=5)
        for stale in (1, 2, 5):
            with self.assertRaises(ContractError):
                live.append(approve(6, stale), now_utc=6)
        live.append(approve(6, 4), now_utc=6)
        pas = self.turn(turns, 6, "我的攀岩教练是谁？", "攀岩馆的🧗教练")
        profile = pas["profiles"]["relationship"]
        view = live.view(now_utc=6)
        self.assertEqual((profile["version"], profile["evidence_id"], profile["evidence_version"]),
                         (3, "relationship.review", view["confirmed"]["seq"]))
        self.assertEqual(view["confirmed"]["supports"], [4])
        self.assertEqual(view["sources"], [dict(id="2", version=2, seq=4, basis="direct_relation",
                                                span_utf16=[6, 14])])
        live.append(receipt(7, "withdraw", id="2", version=3), now_utc=7)
        self.turn(turns, 7, "还去攀岩吗？")

    def test_late_copies_after_terminal_actions_cannot_restore_the_episode(self):
        for end in (receipt(3, "withdraw", id="1", version=2), receipt(3, "revoke", review=2),
                    observation(3, "这局叫我队长", id="1", version=2, basis="temporary_address"),
                    observation(3, id="1", version=2, share="none")):
            with self.subTest(end=end):
                live = load(observation(1), approve(2, 1), end, observation(4))
                with self.assertRaises(ContractError):
                    live.append(approve(5, 4), now_utc=5)
                self.assertFalse(live.view(now_utc=5)["sources"])
                self.turn(Turns(live), 5, "下次攀岩去哪里？")
                live.append(observation(5, episode="new-trip"), now_utc=5)
                live.append(approve(6, 5), now_utc=6)
                self.turn(Turns(live), 6, "又去攀岩吗？", "我们是攀岩搭档")

    def test_unreviewed_withdrawal_and_temporary_address_are_not_durable(self):
        temporary = "排练时暂时叫我船长"
        for first in (observation(1, temporary, basis="temporary_address"),
                      observation(1, share="none"), observation(1, expires_utc=2)):
            with self.subTest(first=first):
                live = load(first, observation(2))
                with self.assertRaises(ContractError):
                    live.append(approve(3, 2), now_utc=3)
                self.assertEqual(live.host_profiles(now_utc=3), [])
        live = load(observation(1), observation(2), receipt(3, "withdraw", id="1", version=2))
        with self.assertRaises(ContractError):
            live.append(approve(4, 2), now_utc=4)
        live.append(observation(4, temporary, basis="temporary_address", episode="stage"), now_utc=4)
        live.append(observation(5, temporary, basis="temporary_address", episode="encore"), now_utc=5)
        with self.assertRaises(ContractError):
            live.append(approve(6, 4, 5), now_utc=6)
        turns = Turns(live)
        self.turn(turns, 6, "还叫船长吗？")
        live.append(observation(6, "我们是帆船队友", episode="race"), now_utc=6)
        live.append(approve(7, 6), now_utc=7)
        self.turn(turns, 7, "帆船赛几点开始？", "我们是帆船队友")
        self.turn(turns, 8, "排练要叫船长吗？")

    def test_grant_ceiling_future_rejection_and_delayed_replay(self):
        for source_end, review_end in ((8, 25), (24, 8)):
            with self.subTest(source_end=source_end):
                events = [observation(1, expires_utc=source_end), observation(2),
                          approve(3, 2, expires_utc=review_end)]
                live = load(*events)
                turns = Turns(live)
                for event in (observation(4, at_utc=10), approve(4, 1, at_utc=10),
                              receipt(4, "withdraw", id="2", version=2, at_utc=10)):
                    with self.assertRaisesRegex(ContractError, "future"):
                        live.append(event, now_utc=6)
                self.assertEqual(live.view(now_utc=6)["position"], 3)
                self.turn(turns, 7, "攀岩去吗？", "我们是攀岩搭档")
                self.turn(turns, 8, "攀岩去吗？")
                self.assertIsNone(live.view(now_utc=8)["confirmed"])
                self.assertEqual(live.view(now_utc=8)["sources"], [])
                replay = book()
                for event in events:
                    replay.append(event, now_utc=12)
                self.assertEqual(live.host_profiles(now_utc=12), replay.host_profiles(now_utc=12))
                self.turn(Turns(replay), 12, "再去攀岩吗？")
                with self.assertRaises(ContractError):
                    replay.view(now_utc=7)

    def test_correction_cannot_renew_and_exact_withdrawal_still_closes_the_journal(self):
        live = load(observation(1), approve(2, 1, expires_utc=6),
                    observation(3, "攀岩馆的教练", id="1", version=2), approve(4, 3))
        turns = Turns(live)
        self.turn(turns, 5, "攀岩课几点？", "攀岩馆的教练")
        self.assertEqual(live.host_profiles(now_utc=5)[-1]["expires_utc"], 6)
        self.turn(turns, 6, "攀岩课几点？")
        close = receipt(5, "withdraw", id="1", version=3, at_utc=6)
        self.assertTrue(live.append(close, now_utc=6))
        self.assertFalse(live.append(close, now_utc=6))
        self.assertTrue(live.host_profiles(now_utc=6)[-1]["withdrawn"])
        self.assertEqual(len(live.host_profiles(now_utc=6)), 4)
        self.turn(turns, 7, "攀岩课几点？")
        with self.assertRaises(ContractError):
            live.append(receipt(6, "revoke", review=4), now_utc=7)

    def test_habit_needs_independent_episodes_and_loses_all_support_on_withdrawal(self):
        def practice(seq, episode):
            return observation(seq, "我和你周末一起练陶艺", claim="pottery", basis="habit_observation", episode=episode)

        live = load(practice(1, "kiln"), practice(2, "kiln"), practice(3, "glaze"))
        with self.assertRaises(ContractError):
            live.append(approve(4, 1, 2), now_utc=4)
        live.append(approve(4, 1, 3), now_utc=4)
        turns = Turns(live)
        self.turn(turns, 4, "要备陶艺工具吗？", "我和你周末一起练陶艺")
        self.turn(turns, 5, "我和你周末一起去买菜吗？")
        live.append(receipt(5, "withdraw", id="2", version=2), now_utc=5)
        self.turn(turns, 6, "陶艺工具找到了吗？")
        live.append(practice(6, "glaze"), now_utc=6)
        live.append(practice(7, "slip"), now_utc=7)
        with self.assertRaises(ContractError):
            live.append(approve(8, 6, 7), now_utc=8)

    def test_scope_claim_and_episode_are_independent(self):
        first = observation(1)
        live = load(first, approve(2, 1))
        for change in (dict(agent="peer"), dict(audience="peer"), dict(room="pier"),
                       dict(visibility="group"), dict(channel="letter")):
            other = book(**change)
            with self.assertRaises(ContractError):
                other.append(first, now_utc=2)
            session = PasSession(scope=other.scope, self_speaker=change.get("audience", "user"),
                                 agent=change.get("agent", "voice"), zone="UTC",
                                 tokenizer="test-codepoints", count_tokens=len, budget_tokens=512)
            message = dict(scope=other.scope, speaker=change.get("audience", "user"),
                           id="same", version=1, text="去哪攀岩？")
            with self.assertRaisesRegex(ContractError, "profile binding"):
                session.begin([message], activities=[], profiles=live.host_profiles(now_utc=2), now_utc=2)
        live.append(observation(3, "我们是排球队友", claim="net"), now_utc=3)
        live.append(approve(4, 3, expires_utc=7), now_utc=4)
        live.append(receipt(5, "withdraw", id="1", version=2), now_utc=5)
        turns = Turns(live)
        self.turn(turns, 5, "排球在哪？", "我们是排球队友")
        self.turn(turns, 6, "要去攀岩吗？")
        live.append(observation(6), now_utc=6)
        with self.assertRaises(ContractError):
            live.append(approve(7, 6), now_utc=7)
        self.turn(turns, 7, "排球和攀岩都可以。")

    def test_same_ids_and_review_in_group_need_independent_grant(self):
        private = load(observation(1), approve(2, 1))
        group = book(visibility="group")
        for change in (dict(share="private"), dict(share="group", speaker="guest")):
            with self.assertRaises(ContractError):
                group.append(observation(1, scope=group.scope, **change), now_utc=1)
        group.append(observation(1, "攀岩社的同学", scope=group.scope, share="group"), now_utc=1)
        group.append(approve(2, 1, scope=group.scope), now_utc=2)
        private.append(receipt(3, "revoke", review=2), now_utc=3)
        self.turn(Turns(private), 3, "谁去攀岩？")
        self.turn(Turns(group), 3, "谁去攀岩？", "攀岩社的同学")
