"""Role boundaries for promoted heads, including reused predicate pools."""
import unittest

from s90_integrated.schema import utf16_offsets
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.joint import bind_roles
from s90_lanes.joint.evidence import decode_local
from s90_lanes.predicate.api import predict_engine_candidates

from .test_evidence import dialogue


def proposal(text, word, score=.91, *, turn=0):
    left = text.index(word)
    offsets = utf16_offsets(text)
    return dict(span=[turn, offsets[left], offsets[left + len(word)]], score=score,
                evidence=["fusion:alternative"] if score < .5 else [])


def roles(event):
    return {a["role"]: a["span"] for a in event["arguments"]}


class ReportBoundaryTests(unittest.TestCase):
    def test_channel_is_a_source_not_a_second_actor(self):
        for text, source in [("🎈班群里说：“明早停水。”", "班群"), ("公告里说：明早停水。", "公告"),
                             ('校刊里说:"明早停水。"', "校刊")]:
            with self.subTest(text=text):
                turns = dialogue(text)
                expected = proposal(text, source)["span"]
                cue = proposal(text, "说")["span"]
                out = bind_roles(turns)
                check_projection(project(out))
                self.assertEqual(project(out)["candidates"], project(decode_local(turns))["candidates"])
                event, = out["events"]
                self.assertEqual(event["lemma"], "停水")
                self.assertEqual(roles(event), {"time": proposal(text, "明早")["span"]})
                self.assertEqual(event["source_span"], expected)
                self.assertIn(cue, event["attribution"]["evidence"]["quoted"])
                self.assertTrue(event["quoted"])
                self.assertFalse(event["memory_eligible"])
                self.assertTrue(any(a["role"] == "actor" and a["predicate"] == cue
                                    for a in out["argument_candidates"]))
                supplied = bind_roles(turns, [proposal(text, "说", 1.), proposal(text, "停水")])
                self.assertFalse(any(a["predicate"] == cue for a in supplied["triples"]))
                self.assertEqual(supplied["events"][-1]["source_span"], expected)

    def test_partial_reporting_verb_cannot_turn_the_rest_into_a_destination(self):
        text = "她回答没有。"
        turns = dialogue("小王买了衣服吗？", text)
        out = bind_roles(turns)
        retained = {tuple(c["predicate"]) for c in out["candidates"]}
        self.assertIn((1, 1, 2), retained)
        self.assertIn((1, 2, 3), retained)
        self.assertEqual([e["lemma"] for e in out["events"]], ["买", "没有"])
        self.assertEqual(roles(out["events"][-1]), {"actor": [0, 0, 2], "theme": [0, 4, 6]})

    def test_report_cue_cannot_lend_its_left_context_to_the_embedded_predicate(self):
        for text, word, actor in [
                ("🎈小吴说小秦修了车。", "修", "小秦"),
                ("小吴告诉我小秦昨天修了车。", "修", "小秦"),
                ("小吴表示没买花。", "买", None),
                ("她说没有。", "有", None)]:
            with self.subTest(text=text):
                turns = dialogue(text)
                out = bind_roles(turns, [proposal(text, word, 1.)])
                for event in out["events"]:
                    self.assertTrue(event["quoted"])
                    self.assertFalse(event["memory_eligible"])
                    self.assertEqual(roles(event).get("actor"), proposal(text, actor)["span"] if actor else None)
                if actor:
                    self.assertEqual(len(out["events"]), 1)
                    self.assertEqual(roles(out["events"][0])["theme"], proposal(text, "车")["span"])
                else:
                    self.assertTrue(out["candidates"])
                    self.assertFalse(any(a["role"] == "actor" for a in out["argument_candidates"]))

    def test_explicit_speech_and_ordinary_lexical_subjects_survive(self):
        for text, word, actor in [
                ("小周说：“明早停水。”", "说", "小周"),
                ("小周在群里说：“明早停水。”", "说", "小周"),
                ("小周说了声谢谢。", "说", "小周"),
                ("🎈这本小说卖了三册。", "卖", "这本小说")]:
            with self.subTest(text=text):
                out = bind_roles(dialogue(text), [proposal(text, word, 1.)])
                event, = out["events"]
                self.assertEqual(roles(event)["actor"], proposal(text, actor)["span"])


class PolarTailTests(unittest.TestCase):
    def test_question_tail_does_not_expand_a_promoted_object_or_case_phrase(self):
        for text, word, expected in [
                ("🎈你买车票了没？", "买", dict(actor="你", theme="车票")),
                ("小王去公园了没有？", "去", dict(actor="小王", location="公园")),
                ("你给小周寄了两本书没有？", "寄", dict(actor="你", recipient="小周", theme="两本书")),
                ("你把手表放在桌上了没？", "放", dict(actor="你", theme="手表", location="桌上")),
                ("你把早餐送给小林了没？", "送", dict(actor="你", theme="早餐", recipient="小林")),
                ("你看过这本书没有啊?", "看", dict(actor="你", theme="这本书")),
                ("你给小周送花了没？", "送", dict(actor="你", recipient="小周", theme="花"))]:
            with self.subTest(text=text):
                turns = dialogue(text)
                seed = proposal(text, word, .45)
                out = bind_roles(turns, [seed])
                event, = out["events"]
                selected = roles(event)
                self.assertEqual(selected, {k: proposal(text, v)["span"] for k, v in expected.items()})
                self.assertEqual(out["candidates"][0]["confidence"], seed["score"])
                self.assertEqual(event["predicate"], seed["span"])
                self.assertFalse(event["memory_eligible"])
                self.assertTrue(event["attribution"]["cues"]["question"])
                offered = {(a["role"], tuple(a["span"])) for a in out["argument_candidates"]}
                self.assertTrue(all((role, tuple(span)) in offered for role, span in selected.items()))

    def test_tail_cannot_become_the_source_of_a_later_answer(self):
        turns = dialogue("🎈你买车票了没？", "还没，月底再买。")
        out = bind_roles(turns)
        question, answer = out["events"]
        self.assertEqual(roles(question)["theme"], [0, 4, 6])
        self.assertEqual(roles(answer), dict(actor=[0, 2, 3], theme=[0, 4, 6], time=[1, 3, 5]))
        theme, = [a for a in answer["arguments"] if a["role"] == "theme"]
        self.assertEqual(theme["antecedent"]["span"], [0, 4, 6])
        self.assertFalse(answer["memory_eligible"])

    def test_negation_and_nonfinal_strings_remain_lexical(self):
        for text, word, role, expected in [
                ("小林没有买花。", "买", "theme", "花"),
                ("小林买了没有糖的点心？", "买", "theme", "没有糖的点心"),
                ("你看过没有结尾的书？", "看", "theme", "没有结尾的书"),
                ("他们讨论沉没？", "讨论", "theme", "沉没")]:
            with self.subTest(text=text):
                event, = bind_roles(dialogue(text), [proposal(text, word)])["events"]
                self.assertEqual(roles(event)[role], proposal(text, expected)["span"])
                if text.startswith("小林没有"):
                    self.assertTrue(event["negated"])


class AffectedBoundaryTests(unittest.TestCase):
    def test_a_promoted_action_cannot_lend_its_stem_to_the_patient(self):
        for device, verb in [("车胎", "打气"), ("小台灯", "充电"), ("桌子", "刷漆"),
                             ("冷风机", "清灰"), ("小木桌", "补漆")]:
            with self.subTest(device=device):
                question = f"🎈你给{device}{verb}了没？"
                turns = dialogue(question, "还没，月底再弄。")
                seeds = [proposal(question, "给", .9), proposal(question, verb[-1], .91),
                         proposal(question, verb, .2), proposal(turns[1]["text"], "弄", turn=1)]
                if device.startswith("冷"):
                    seeds.append(proposal(question, "冷", .92))
                out = bind_roles(turns, seeds)
                check_projection(project(out))
                first, reply = out["events"]
                patient = proposal(question, device)["span"]
                self.assertEqual(first["lemma"], verb)
                self.assertEqual(roles(first), {"actor": [0, 2, 3], "theme": patient})
                self.assertEqual(roles(reply), dict(roles(first), time=[1, 3, 5]))
                inherited, = [a for a in reply["arguments"] if a["role"] == "theme"]
                self.assertEqual(inherited["antecedent"]["predicate"], first["predicate"])
                self.assertFalse(reply["memory_eligible"])
                self.assertEqual(sorted(c["span"] for c in seeds), [c["predicate"] for c in out["candidates"]])
                self.assertTrue(any(a["predicate"] == seeds[1]["span"] and a["role"] == "recipient"
                                    and a["span"][2] > patient[2] for a in out["argument_candidates"]))

    def test_engine_pool_keeps_the_whole_patient(self):
        for device, verb in [("车胎", "打气"), ("桌子", "刷漆")]:
            text = f"你给{device}{verb}了没？"
            turns = dialogue(text)
            event, = bind_roles(turns, predict_engine_candidates(turns))["events"]
            self.assertEqual(event["lemma"], verb)
            self.assertEqual(roles(event), {"actor": [0, 0, 1], "theme": [0, 2, 4]})

    def test_real_recipients_and_nominal_gifts_do_not_license_a_cut(self):
        for text, name, gift in [("你给小周蛋糕了没？", "小周", "蛋糕"),
                                 ("你给小林一束花了没？", "小林", "一束花")]:
            with self.subTest(text=text):
                seeds = [proposal(text, "给", 1.), proposal(text, gift[-2:], .05)]
                event, = bind_roles(dialogue(text), seeds)["events"]
                self.assertEqual(event["lemma"], "给")
                self.assertEqual(roles(event), dict(actor=[0, 0, 1], recipient=proposal(text, name)["span"],
                                                    theme=proposal(text, gift)["span"]))
