"""Synthetic black-box PAS probes. Run: python -B -m unittest -v scripts.test_pas91_contract"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import Event
from unittest import TestCase, main
from unittest.mock import Mock

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s90_integrated.schema import ContractError
from s90_lanes.affect import PasSession


def session(counter):
    return PasSession(scope="room", self_speaker="reader", agent="voice", zone="UTC",
                      tokenizer="local-probe", count_tokens=counter, budget_tokens=1024)


def turn(key, text, speaker="reader"):
    return dict(scope="room", id=key, version=1, speaker=speaker, text=text, allow_context=True)


def profile(persona=False):
    kind = "personality" if persona else "relationship"
    return dict(scope="room", agent="voice", audience="reader", id=kind, version=1, at_utc=3600,
                origin="personality.published" if persona else "relationship.confirmed",
                evidence_id=kind + "-review", evidence_version=1, allow_context=True, expires_utc=6000,
                text="用词比较轻快。" if persona else "常一起交换书签。")


def activity():
    return dict(scope="room", agent="voice", audience="reader", id="walk", version=1, at_utc=3600,
                phase="completed", origin="life.experienced", allow_context=True, impact=0.5,
                life="在河边散了步。", mood="心里轻快了些。")


def withdraw(row):
    tombstone = dict(scope=row["scope"], id=row["id"], version=row["version"] + 1)
    if "speaker" in row:
        return dict(tombstone, speaker=row["speaker"], withdrawn=True)
    tombstone.update(agent=row["agent"], audience=row["audience"], at_utc=4800)
    if "phase" in row:
        return dict(tombstone, phase="withdrawn")
    return dict(tombstone, origin=row["origin"], withdrawn=True)


def begin(live, messages, profiles=None, activities=None):
    return live.begin(messages, profiles=[] if profiles is None else profiles,
                      activities=[] if activities is None else activities, now_utc=5400)


def payloads(counter):
    return [call.args[0] for call in counter.call_args_list]


def context(out):
    return json.loads(out["pas"]["packet"]["request_json"])["context"]


class PasContract(TestCase):
    def test_slot_identity_and_evidence_survive_withdrawal_and_redelivery(self):
        counter = Mock(side_effect=len)
        live = session(counter)
        peer = turn("peer", "早。", speaker="other")
        first = profile()
        second = dict(first, version=2, at_utc=4200, evidence_id="another-review", text="常聊画展。")
        journal = [first, second, withdraw(second)]
        self.assertIsNone(begin(live, [peer], journal))
        messages = [peer, turn("next", "下午好。")]
        fresh = dict(first, version=4, at_utc=5100, evidence_version=2, text="最近聊的是陶艺。")
        for change in (dict(evidence_version=1), dict(id="other-slot"), dict(version=5), dict(at_utc=4700)):
            with self.subTest(change=change), self.assertRaises(ContractError):
                begin(live, messages, [*journal, dict(fresh, **change)])
        counter.assert_not_called()
        complete = [*journal, fresh, first, second, withdraw(second)]
        out = begin(live, messages, complete)
        self.assertEqual(out["pas"]["profiles"], {"relationship": fresh})
        self.assertEqual(context(out), [dict(relationship=fresh["text"])])
        counter.reset_mock()
        self.assertIsNone(begin(live, messages, [*journal, fresh]))
        counter.assert_not_called()

    def test_latest_refusal_or_expiry_never_falls_back_even_for_counting(self):
        first = profile()
        for change in (dict(allow_context=False), dict(expires_utc=5400)):
            with self.subTest(change=change):
                counter = Mock(side_effect=len)
                second = dict(first, version=2, evidence_version=2, text="一起去过书展。", **change)
                out = begin(session(counter), [turn("one", "你好。")], [first, second, first])
                self.assertEqual(context(out), [])
                self.assertFalse(out["pas"]["profiles"])
                self.assertEqual([json.loads(raw)["context"] for raw in payloads(counter)], [[]])

    def test_rejected_control_delivery_pins_each_independent_withdrawal(self):
        counter = Mock(side_effect=len)
        live = session(counter)
        peer = turn("peer", "早。", speaker="other")
        plan, receipt = profile(), activity()
        self.assertIsNone(begin(live, [peer], [plan], [receipt]))
        plans = [plan, withdraw(plan)]
        activities = [receipt, withdraw(receipt)]
        with self.assertRaises(ContractError):
            begin(live, [peer], plans, [*activities, dict(receipt, id="bad", audience="other")])
        messages = [peer, turn("next", "下午好。")]
        for stale_plans, stale_activities in (([plan], activities), (plans, [receipt])):
            with self.assertRaises(ContractError):
                begin(live, messages, stale_plans, stale_activities)
        counter.assert_not_called()
        out = begin(live, messages, [*plans, plan], [*activities, receipt])
        self.assertEqual(context(out), [])
        self.assertEqual(payloads(counter), [out["pas"]["packet"]["request_json"]])

    def test_peer_reply_and_misbound_withdrawals_never_reach_counter(self):
        counter = Mock(side_effect=len)
        live = session(counter)
        peer = turn("peer", "我买了咖啡。", speaker="other")
        plans, activities = [profile()], [activity()]
        self.assertIsNone(begin(live, [peer], plans, activities))
        with self.assertRaises(ContractError):
            begin(live, [peer, dict(withdraw(peer), speaker="reader")], plans, activities)
        for journal in (plans, activities):
            for field in ("scope", "agent", "audience"):
                with self.subTest(origin=journal[0]["origin"], field=field), self.assertRaises(ContractError):
                    forged = dict(withdraw(journal[0]), **{field: "other"})
                    begin(live, [peer], [*plans, forged] if journal is plans else plans,
                          [*activities, forged] if journal is activities else activities)
        reply = dict(turn("reply", "我喝了咖啡。"), reply_to=["peer", 1])
        denied = begin(live, [peer, reply], plans, activities)
        self.assertEqual(denied["pas"]["packet"]["status"], "unavailable")
        self.assertIsNone(denied["pas"]["packet"]["request_json"])
        counter.assert_not_called()
        allowed = begin(live, [peer, reply, turn("new", "你好。")], plans, activities)
        self.assertEqual(allowed["pas"]["profiles"]["relationship"], plans[0])
        self.assertEqual(allowed["pas"]["living"]["source"]["audience"], "reader")

    def test_full_trial_cost_rejects_only_the_expensive_combination(self):
        for expensive in ("relationship", "personality"):
            with self.subTest(expensive=expensive):
                self.check_full_cost(expensive)

    def check_full_cost(self, expensive):
        def cost(raw):
            kinds = {key for group in json.loads(raw)["context"] for key in group}
            return len(raw.encode("utf-8")) + (1024 if {"life", expensive} <= kinds else 0)

        counter = Mock(side_effect=cost)
        current = turn("one", '  🪁 "原句"\\\n下一行。  ')
        receipt = activity()
        plans = {"relationship": profile(), "personality": profile(True)}
        out = begin(session(counter), [current], list(plans.values()), [receipt])
        packet = out["pas"]["packet"]
        trials = payloads(counter)
        pair = dict(life=receipt["life"], mood=receipt["mood"])
        kept = "personality" if expensive == "relationship" else "relationship"
        selected = [pair, {kept: plans[kept]["text"]}]
        for raw in trials:
            request = json.loads(raw)
            self.assertEqual(request, dict(messages=[dict(role="user", content=current["text"])],
                                           context=request["context"]))
            for group in request["context"]:
                self.assertIn(group, [pair, {kept: plans[kept]["text"]}, {expensive: plans[expensive]["text"]}])
        self.assertEqual(json.loads(trials[0])["context"], [])
        self.assertTrue(any(cost(raw) > packet["budget_tokens"] for raw in trials))
        self.assertEqual(packet["counter_calls"], len(trials))
        self.assertEqual(packet["current_tokens"], cost(trials[0]))
        self.assertIn(packet["request_json"], trials)
        self.assertEqual(context(out), selected)
        self.assertEqual(packet["tokens"], cost(packet["request_json"]))
        self.assertLessEqual(packet["tokens"], packet["budget_tokens"])
        self.assertEqual(packet["material_count"], 3)
        self.assertEqual(out["pas"]["profiles"], {kept: plans[kept]})

    def test_failed_late_count_retries_same_revision_and_unspent_pair_once(self):
        counter = Mock(side_effect=len)
        live = session(counter)
        old = turn("old", "我买了茶。")
        edit = dict(old, version=2, text="我买了咖啡。")
        begin(live, [old])
        begin(live, [old, edit])
        counter.reset_mock()
        messages = [old, edit, turn("now", "我喝了咖啡。"), old]
        plans, activities = [profile()], [activity()]
        counter.side_effect = lambda raw: False if '"relationship"' in raw else len(raw)
        with self.assertRaises(ContractError):
            begin(live, messages, plans, activities)
        counter.side_effect = len
        out = begin(live, messages, plans, activities)
        for raw in payloads(counter):
            self.assertNotIn(dict(memory=old["text"]), json.loads(raw)["context"])
        self.assertEqual(out["pas"]["context"][0]["source"], dict(id="old", version=2, speaker="reader"))
        self.assertEqual(context(out), [dict(memory=edit["text"]),
                                        dict(life=activities[0]["life"], mood=activities[0]["mood"]),
                                        dict(relationship=plans[0]["text"])])
        counter.reset_mock()
        self.assertIsNone(begin(live, messages, plans, activities))
        counter.assert_not_called()
        after = begin(live, [*messages, turn("next", "晚安。")], plans, activities)
        self.assertIsNone(after["pas"]["living"])

    def test_normalized_history_veto_does_not_spend_or_reserve_half_a_pair(self):
        live = session(len)
        messages = [turn("one", "我买了咖啡。"), turn("two", "我喝了咖啡。")]
        begin(live, messages[:1])
        receipt = dict(activity(), life="Ｃａｆé！", mood="　我买了咖啡！")
        plans = [dict(profile(), text="cafe\u0301。"), dict(profile(True), text="ＣＡＦÉ!")]
        first = begin(live, messages, plans, [receipt])
        self.assertEqual(context(first), [dict(memory=messages[0]["text"]), dict(relationship=plans[0]["text"])])
        messages.append(turn("three", "晚安。"))
        second = begin(live, messages, plans, [receipt])
        self.assertEqual(context(second), [dict(life=receipt["life"], mood=receipt["mood"])])
        edited = dict(receipt, version=2, life="café。", mood=messages[0]["text"])
        messages.append(turn("four", "早安。"))
        third = begin(live, messages, plans, [receipt, edited])
        self.assertEqual(context(third), [dict(relationship=plans[0]["text"])])

    def test_withdrawal_during_base_count_excludes_text_from_later_trials(self):
        for kind in ("profile", "activity", "message"):
            with self.subTest(kind=kind):
                self.check_withdrawal(kind)

    def check_withdrawal(self, kind):
        entered, resume = Event(), Event()

        def count(raw):
            entered.set()
            if not resume.wait(timeout=5):
                raise TimeoutError("host did not release local counter")
            return len(raw)

        counter = Mock(side_effect=count)
        live = session(counter)
        messages, plans, activities = [turn("one", "下午好。")], [profile(), profile(True)], [activity()]
        journal = {"profile": plans, "activity": activities, "message": messages}[kind]
        original = journal[0]
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(begin, live, messages, plans, activities)
            try:
                self.assertTrue(entered.wait(timeout=5), "base counter not called")
                journal.append(withdraw(original))
            finally:
                resume.set()
            with self.assertRaises(ContractError):
                pending.result(timeout=5)
        trials = [json.loads(raw) for raw in payloads(counter)]
        self.assertEqual(trials[0]["context"], [])
        counter.reset_mock()
        with self.assertRaises(ContractError):
            begin(live, messages[:1], plans[:2], activities[:1])
        counter.assert_not_called()
        retry = begin(live, messages, plans, activities)
        if kind == "message":
            self.assertIsNone(retry)
            counter.assert_not_called()
        else:
            self.assertEqual(bool(retry["pas"]["living"]), kind != "activity")
            self.assertEqual("relationship" in retry["pas"]["profiles"], kind != "profile")
        retired = {original[key] for key in ("text", "life", "mood") if key in original}
        stale_calls = []
        for index, request in enumerate(trials[1:], start=2):
            texts = {item["content"] for item in request["messages"]}
            texts.update(text for group in request["context"] for text in group.values())
            if retired & texts:
                stale_calls.append(index)
        self.assertEqual(stale_calls, [], f"{kind} withdrawn during call 1, still counted on {stale_calls}")


if __name__ == "__main__":
    main()
