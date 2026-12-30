"""Counterfactual checks for role ranking with a fixed proposal pool."""
import unittest
from unittest.mock import patch

from s90_lanes.argument import readings
from s90_lanes.argument.spans import Dialogue, Frame
from s90_lanes.eval.worker import check_projection, project

from . import bind_roles, evidence
from .alignment import AlignedSources
from .test_evidence import dialogue
from .test_role_boundaries import proposal, roles


def _pool(result):
    return ([(c["predicate"], c["confidence"], c["evidence"]) for c in result["candidates"]],
            [(a["predicate"], a["role"], a["span"]) for a in result["argument_candidates"]])


def _history_errors(counts):
    return {k: v for k, v in counts.items() if k != "exact"}


class SubjectRanking(unittest.TestCase):
    def test_objectless_pickup_request_disambiguates_an_arrival(self):
        for text, head, noun in [
                ("🎈望远镜到了，你帮忙取一下。", "到", "望远镜"),
                ("灯罩已经到了，请去领取。", "到", "灯罩"),
                ("画框送到了,麻烦您签收一下！", "送到", "画框"),
                ("工具箱到了，帮我取回来吧", "到", "工具箱")]:
            with self.subTest(text=text):
                turns, seed = dialogue(text), proposal(text, head)
                span = proposal(text, noun)["span"]
                with patch.object(readings, "_rank_subject", new=lambda *_: None):
                    before = bind_roles(turns, [seed])
                after = bind_roles(turns, [seed])
                self.assertEqual(_pool(before), _pool(after))
                self.assertEqual(roles(before["events"][0]), dict(actor=span))
                event, = after["events"]
                self.assertEqual(roles(event), dict(theme=span))
                self.assertIn("cue:pickup", event["arguments"][0]["evidence"])
                ranked = [r["roles"] for r in after["candidates"][0]["readings"]]
                self.assertEqual(ranked[0], roles(event))
                self.assertIn(dict(actor=span), ranked)
                check_projection(project(after))

    def test_collection_requires_an_adjacent_request_with_an_open_object(self):
        for text in ("客人到了，你帮忙取一下。", "两位顾客到了，请去领取。", "小郑到了，麻烦您签收。",
                     "大伟到了，你帮忙取一下钥匙。", "大伟到了，你帮忙取一下，行吗？",
                     "大伟到了，你帮忙接一下。", "大伟到了，你别去取。", "大伟到了。你帮忙取一下。",
                     "大伟到了吗，你帮忙取一下。", "大伟到了，我已经取了。", "大伟到了，签收。"):
            with self.subTest(text=text):
                out = bind_roles(dialogue(text), [proposal(text, "到")])
                subject = proposal(text, text.split("到")[0])["span"]
                self.assertEqual(roles(out["events"][0]), dict(actor=subject))

    def test_same_spans_different_top_reading(self):
        for text, word, subject, cue in [
                ("🎈几何非常难。", "难", "几何", "degree"),
                ("这条路好窄！", "窄", "这条路", "degree"),
                ("院子里的花都枯了。", "枯", "院子里的花", "change-of-state"),
                ("树上的叶子黄了。", "黄", "树上的叶子", "change-of-state"),
                ("包裹昨天到了。", "到", "包裹", "arrival"),
                ("两箱零件还没运到。", "运到", "两箱零件", "arrival")]:
            with self.subTest(text=text):
                turns, seed = dialogue(text), proposal(text, word)
                span = proposal(text, subject)["span"]
                with patch.object(readings, "_rank_subject", return_value=None):
                    before = bind_roles(turns, [seed])
                after = bind_roles(turns, [seed])
                check_projection(project(after))
                self.assertEqual(_pool(before), _pool(after))
                self.assertEqual(roles(before["events"][0])["actor"], span)
                event, = after["events"]
                wanted = dict(theme=span)
                if "昨天" in text:
                    wanted["time"] = proposal(text, "昨天")["span"]
                self.assertEqual(roles(event), wanted)
                self.assertEqual(after["candidates"][0]["readings"][0]["roles"], wanted)
                theme, = [a for a in event["arguments"] if a["role"] == "theme"]
                self.assertIn("cue:" + cue, theme["evidence"])
                self.assertFalse(event["memory_eligible"])

    def test_agentive_and_transitive_controls(self):
        for text, word, actor in [("小任到了。", "到", "小任"),
                                  ("大伟还没到。", "到", "大伟"),
                                  ("两位顾客到了。", "到", "两位顾客"),
                                  ("我的朋友到了。", "到", "我的朋友"),
                                  ("快递员送到了。", "送到", "快递员"),
                                  ("团队收到货物。", "收到", "团队"),
                                  ("公司寄到了仓库。", "寄到", "公司"),
                                  ("社区非常支持比赛。", "支持", "社区")]:
            with self.subTest(text=text):
                result = bind_roles(dialogue(text), [proposal(text, word)])
                event, = result["events"]
                self.assertEqual(roles(event)["actor"], proposal(text, actor)["span"])


class VocativeRanking(unittest.TestCase):
    def test_address_before_request_can_supply_the_actor(self):
        for text, word, name, obj in [
                ("🎈小兰，记得带雨伞。", "带", "小兰", "雨伞"),
                ("王老师，麻烦看看附件。", "看看", "王老师", "附件"),
                ("小江,务必保存文件。", "保存", "小江", "文件"),
                ("姐姐，记得把信寄了。", "寄", "姐姐", "信")]:
            turns, seed = dialogue(text), proposal(text, word)
            with self.subTest(text=text):
                output = bind_roles(turns, [seed])
                event, = output["events"]
                self.assertEqual(roles(event), dict(actor=proposal(text, name)["span"],
                                                    theme=proposal(text, obj)["span"]))
                self.assertEqual(output["candidates"][0]["readings"][0]["roles"], roles(event))
                self.assertFalse(event["memory_eligible"])
                self.assertEqual(event["factuality"], "not_asserted")
                actor, = [a for a in event["arguments"] if a["role"] == "actor"]
                self.assertIn("frame:vocative", actor["evidence"])
                self.assertNotIn("antecedent", actor)
                check_projection(project(output))

    def test_address_must_be_complete_and_the_instruction_unambiguous(self):
        for text in ("我见过小周，记得带包。", "我和小周，记得带包。", "小周，我记得带包。",
                     "小周，记得小吴带包。", "小周，记得带过包。", "小周说，记得带包。",
                     "小周，记得带了包。", "小区，记得带包。",
                     "她，记得带包。", "小周，带包。", "小周；记得带包。"):
            with self.subTest(text=text):
                output = bind_roles(dialogue(text), [proposal(text, "带")])
                self.assertTrue(output["events"])
                self.assertFalse(any("frame:vocative" in a["evidence"]
                                     for a in output["argument_candidates"]))

    def test_unseeded_ranking_keeps_the_object_and_the_address(self):
        turns = dialogue("小江，记得交申请表。")
        with patch.object(readings, "_rank_vocative", return_value=None):
            old = bind_roles(turns)
        out = bind_roles(turns)
        self.assertEqual(_pool(old), _pool(out))
        previous, = [c for c in old["candidates"] if c["predicate"] == [0, 5, 6]]
        self.assertEqual(previous["readings"][0]["roles"]["actor"], [0, 3, 5])
        self.assertEqual(old["events"][-1]["lemma"], "申请")
        self.assertEqual(out["events"][-1]["lemma"], "交")
        self.assertEqual(roles(out["events"][-1]), dict(actor=[0, 0, 2], theme=[0, 6, 9]))
        self.assertFalse(out["events"][-1]["memory_eligible"])


class PoolComparison(unittest.TestCase):
    def test_patient_support_is_local_to_the_reading_and_ties_are_stable(self):
        text = "我给车胎打气了。"
        seed = proposal(text, "打气")
        frame = Frame(Dialogue(dialogue(text), [seed]), tuple(seed["span"]))
        frame.add("actor", 0, 1, "subject", .91)
        frame.add("recipient", 2, 4, "preposition", .94, "给")
        frame.add("theme", 2, 4, "affected", .94, "给")
        actor, recipient, patient = frame.options.values()
        choices = [readings.Reading(args, 0.) for args in (
            (actor, recipient), (patient, actor), (actor,), (patient,), ())]
        # Each edge has factor 4. Only the actor plus patient earns a
        # further factor of 4, even though all readings share the frame.
        confidence, ranked = evidence._marginal(frame, choices, .5, True)
        self.assertAlmostEqual(confidence, 89 / 94)
        self.assertEqual(ranked, [(w / 89, choices[i]) for i, w in
                                  [(1, 64), (0, 16), (2, 4), (3, 4), (4, 1)]])
        with patch.object(evidence, "_factor", side_effect=AssertionError("unexpected feedback")):
            confidence, ranked = evidence._marginal(frame, choices, .5, False)
        self.assertEqual(confidence, .5)
        self.assertEqual(ranked, [(.2, reading) for reading in choices])

    def test_only_a_marked_endpoint_can_support_a_rescheduled_theme(self):
        text = "今天把展览改到周五。"
        seed = proposal(text, "改")
        frame = Frame(Dialogue(dialogue(text), [seed]), tuple(seed["span"]))
        frame.add("time", 0, 2, "time", .96)
        frame.add("theme", 3, 5, "preposition", .94, "把")
        frame.add("time", 7, 9, "postposition", .94, "到")
        today, obj, friday = frame.options.values()
        choices = [readings.Reading(args, 0.) for args in (
            (today, obj), (friday, obj), (friday,), ())]
        confidence, ranked = evidence._marginal(frame, choices, .5, True)
        self.assertAlmostEqual(confidence, 77 / 81)
        self.assertEqual(ranked, [(w / 77, choices[i]) for i, w in
                                  [(1, 64), (0, 8), (2, 4), (3, 1)]])

    def test_only_surviving_edges_receive_support_once_per_head(self):
        text = "🎈纸盒放在桌上。"
        seed = proposal(text, "放")
        frame = Frame(Dialogue(dialogue(text), [seed]), tuple(seed["span"]))
        frame.add("theme", 1, 3, "fronted", .74)
        frame.add("actor", 1, 3, "subject", .74)
        frame.add("location", 5, 7, "postposition", .94, "在")
        obj, unused, place = frame.options.values()
        choices = [readings.Reading(args, 0.) for args in ((), (obj,), (place,), (obj, place))]
        with patch.object(evidence, "_factor", wraps=evidence._factor) as factor:
            confidence, ranked = evidence._marginal(frame, choices, .5, True)
        self.assertEqual([call.args[0] for call in factor.call_args_list], [obj, place])
        self.assertNotIn(unused, ranked[0][1].arguments)
        self.assertEqual([r.arguments for _, r in ranked], [(obj, place), (place,), (obj,), ()])
        # 放 licenses existential location support, so weights are
        # 1, 2, 4 and 2 * 4 * 4, against four equal unit priors.
        self.assertAlmostEqual(confidence, 39 / 43)
        self.assertAlmostEqual(sum(p for p, _ in ranked), 1.)

    def test_development_buckets(self):
        from s90_lanes.eval.dataset import read_rows
        from s90_lanes.eval.recompute import cross_check, diagnostics
        from s90_lanes.predicate.api import predict_engine_candidates

        for split in ("train", "dev"):
            rows = read_rows(split)
            for engine in (False, True):
                with self.subTest(split=split, engine=engine):
                    old, local, new = {}, {}, {}
                    for row in rows:
                        turns = row["turns"]
                        pool = predict_engine_candidates(turns) if engine else None
                        with patch.object(AlignedSources, "_placement", new=lambda *_: None):
                            with patch.multiple(readings, _rank_subject=lambda *_: None,
                                                _rank_vocative=lambda *_: None):
                                before = bind_roles(turns, pool)
                            middle = bind_roles(turns, pool)
                        after = bind_roles(turns, pool)
                        old[row["id"]] = project(before)
                        local[row["id"]] = project(middle)
                        new[row["id"]] = project(after)
                        self.assertEqual(_pool(before), _pool(middle))
                        self.assertEqual(_pool(before), _pool(after))
                    base, staged, ranked = (cross_check(rows, arm) for arm in (old, local, new))
                    self.assertLessEqual(ranked["attribute_misses"]["factuality"],
                                         base["attribute_misses"]["factuality"])
                    history = diagnostics(rows, old)["history"]
                    self.assertEqual(history, diagnostics(rows, local)["history"])
                    self.assertEqual(_history_errors(history), _history_errors(diagnostics(rows, new)["history"]))
                    self.assertEqual(base["argument_oracle_hit"], ranked["argument_oracle_hit"])
                    self.assertGreaterEqual(ranked["strict_complete_event_accuracy"], base["strict_complete_event_accuracy"])
                    self.assertGreaterEqual(ranked["role_f1"], base["role_f1"])
                    self.assertGreaterEqual(ranked["historical_role_hit"], base["historical_role_hit"])
                    if split == "train":
                        self.assertLess(staged["role_misses"]["wrong_choice"], base["role_misses"]["wrong_choice"])
                        self.assertLess(ranked["role_misses"]["wrong_choice"], staged["role_misses"]["wrong_choice"])
                        self.assertGreater(ranked["historical_role_hit"], staged["historical_role_hit"])
                    else:
                        self.assertEqual(ranked["role_misses"], base["role_misses"])


class PlacementRanking(unittest.TestCase):
    def _paired(self, turns, proposals=None):
        sizes = []

        def measure(frame, choices, *args):
            sizes.append((frame.predicate, len(choices)))
            return marginal(frame, choices, *args)

        marginal = evidence._marginal
        with patch.object(evidence, "_marginal", new=measure):
            with patch.object(AlignedSources, "_placement", new=lambda *_: None):
                old = bind_roles(turns, proposals)
            counts = sizes.copy()
            sizes.clear()
            after = bind_roles(turns, proposals)
        self.assertEqual(sizes, counts)
        self.assertEqual(_pool(after), _pool(old))
        self.assertEqual(set(roles(old["events"][-1])), {"location"})
        self.assertTrue(any(c["predicate"] == old["events"][-1]["predicate"] and c["ambiguous_source"]
                            for c in old["candidates"]))
        return after

    def test_two_compatible_sources_fill_one_existing_reading(self):
        for prompt, answer, theme, action, placement in [
                ("洗了围巾吗？", "我洗了，晾在阳台上。", "围巾", "洗", "晾"),
                ("你洗了毛衣吗？", "我洗了，搁在椅背上。", "毛衣", "洗", "搁"),
                ("🎈你买了蛋糕吗？", "我买了，放在冰箱里。", "蛋糕", "买", "放")]:
            with self.subTest(prompt=prompt):
                turns = dialogue(prompt, answer)
                out = self._paired(turns)
                question, reply, last = out["events"]
                self.assertEqual([e["lemma"] for e in out["events"]], [action, action, placement])
                wanted = dict(actor=roles(reply)["actor"], theme=proposal(prompt, theme)["span"],
                              location=proposal(answer, answer.split("在")[-1][:-1], turn=1)["span"])
                self.assertEqual(roles(last), wanted)
                head, = [c for c in out["candidates"] if c["predicate"] == last["predicate"]]
                self.assertFalse(head["ambiguous_source"])
                self.assertTrue(head["alignment"]["selected"])
                self.assertEqual(head["readings"][0]["roles"], wanted)
                self.assertFalse(last["memory_eligible"])
                self.assertEqual(last["status"], "unknown")
                self.assertEqual({a["role"]: a["antecedent"]["predicate"] for a in last["arguments"]
                                  if "antecedent" in a},
                                 {"actor": reply["predicate"], "theme": question["predicate"]})
                check_projection(project(out))

    def test_topic_has_a_mention_anchor_not_a_possessor_predicate(self):
        question = "🎈小林的帽子呢？"
        reply = "我洗了，搁在架子上。"
        turns = dialogue(question, reply)
        # An upstream proposal on the possessor can expose the head noun.
        # Do not cite the possessor as a verb in the answer.
        pool = [proposal(question, "小林", 1.), proposal(reply, "洗", 1., turn=1),
                proposal(reply, "搁", 1., turn=1)]
        out = self._paired(turns, pool)
        last = out["events"][-1]
        self.assertEqual(roles(last), dict(actor=[1, 0, 1], theme=[0, 5, 7], location=[1, 6, 9]))
        theme, = [a for a in last["arguments"] if a["role"] == "theme"]
        self.assertNotIn("antecedent", theme)
        link = out["candidates"][-1]["alignment"]
        mention, = [a for a in link["anchors"] if a.get("kind") == "mention"]
        self.assertNotIn("predicate", mention)
        self.assertEqual(mention["span"], theme["span"])
        self.assertFalse(last["memory_eligible"])

    def test_no_joint_reading_without_a_unique_exchange(self):
        for prompt, answer in [
                ("你买了蛋糕吗？", "我洗了，放在桌上。"),
                ("你买了蛋糕吗？", "我买了水果，放在桌上。"),
                ("你买了蛋糕吗？", "我没买，放在桌上。"),
                ("你买了蛋糕吗？", "小周买了，放在桌上。"),
                ("你买了蛋糕吗？", "我买了。放在桌上。"),
                ("你买了蛋糕吗？", "我买了，放在桌上吗？"),
                ("你买了蛋糕还是面包？", "我买了，放在桌上。"),
                ("你买了蛋糕吗？", "我买了，他放在桌上。"),
                ("小王洗了毛衣吗？", "我洗了，放在柜子里。")]:
            with self.subTest(prompt=prompt, answer=answer):
                out = bind_roles(dialogue(prompt, answer))
                self.assertTrue(out["events"])
                self.assertFalse(any(c.get("alignment", {}).get("relation") == "placement"
                                     for c in out["candidates"]))

    def test_possessive_question_accepts_nonhuman_owners_in_two_speaker_exchanges(self):
        question = "客厅的窗帘呢？"
        reply = "我洗了，晾在阳台上。"
        pool = [proposal(question, "客厅", 1.), proposal(reply, "洗", 1., turn=1),
                proposal(reply, "晾", 1., turn=1)]
        turns = dialogue(question, reply)
        out = self._paired(turns, pool)
        self.assertEqual(roles(out["events"][-1])["theme"], [0, 3, 5])
        for speaker in ("A", "C"):
            group = dialogue(question, reply)
            if speaker == "A":
                group[-1]["speaker"] = speaker
            else:
                group.insert(0, dict(speaker=speaker, text="嗯。"))
            shifted = [dict(c, span=[c["span"][0] + len(group) - 2, *c["span"][1:]]) for c in pool]
            result = bind_roles(group, shifted)
            self.assertFalse(any(c.get("alignment", {}).get("relation") == "placement"
                                 for c in result["candidates"]))

    def test_long_dialogue_keeps_prefix_and_one_bounded_pass_per_head(self):
        turns = dialogue(*(["你洗了毛衣吗？", "我洗了，搁在椅背上。",
                            "换个话题。", "小江，记得交申请表。"] * 10))
        first = bind_roles(turns[:2])
        counts = []
        marginal = evidence._marginal

        def measure(frame, choices, *args):
            counts.append((frame.predicate, len(choices)))
            return marginal(frame, choices, *args)

        with patch.object(evidence, "_marginal", new=measure):
            full = bind_roles(turns)
        self.assertEqual([e for e in full["events"] if e["predicate"][0] < 2], first["events"])
        self.assertEqual([key for key, _ in counts], [tuple(c["predicate"]) for c in full["candidates"]])
        # Up to four live frames can extend the local chart. A placement
        # consumes one of those readings, even in a long conversation.
        self.assertLessEqual(max(n for _, n in counts), readings.LIMIT + 4)
        self.assertTrue(all(0 <= a["predicate"][0] - a["span"][0] <= 4 for a in full["argument_candidates"]))
        self.assertTrue(all(len(c["readings"]) <= 3 for c in full["candidates"]))
