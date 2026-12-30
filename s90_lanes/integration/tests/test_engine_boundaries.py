"""The real engine consumes each adjusted boundary before building role pools."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_lanes.argument import api as arguments
from s90_lanes.argument.voice import surface
from s90_lanes.crossturn import api as tracker
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate import api as predicates
from .test_history import dialogue


class Boundaries(TestCase):
    def test_adjusted_pool_is_shared_by_argument_and_history(self):
        turns = dialogue("🎈我今晚去图书馆了。", "吹干了吗？")
        original = deepcopy(turns)
        baseline = decode_dialogue(turns)
        with patch.object(predicates, "predict_engine_candidates", wraps=predicates.predict_engine_candidates) as propose, \
             patch.object(arguments, "predict_arguments", wraps=arguments.predict_arguments) as bind, \
             patch.object(tracker, "resolve", wraps=tracker.resolve) as resolve:
            out = decode_dialogue(turns, route="s90-engine")
        self.assertEqual((propose.call_count, bind.call_count, resolve.call_count), (1, 1, 1))
        self.assertEqual(turns, original)
        self.assertEqual(baseline, decode_dialogue(turns))
        self.assertFalse(out["diagnostics"]["errors"])
        pool = bind.call_args.args[1]
        self.assertEqual([c["span"] for c in pool], [c["span"] for c in predicates.predict_engine_candidates(turns)])
        active = [c["span"] for c in pool if "fusion:alternative" not in c["evidence"]]
        self.assertEqual(active, [e["predicate"] for e in resolve.call_args.args[1]])
        self.assertEqual([(c["span"], c["evidence"]) for c in pool],
                         [(c["predicate"], c["evidence"]) for c in out["candidates"]])
        self.assertIn([0, 5, 6], active)
        self.assertIn([1, 0, 2], active)
        self.assertNotIn([1, 1, 2], active)
        self.assertGreater(out["diagnostics"]["boundary_frames"], 0)
        check_projection(out)

    def test_operator_requires_a_local_head(self):
        for text, head, operator in (("我想买花。", "买", "想"), ("我给他买了花。", "买", "给"),
                                     ("拿抹布擦一下。", "擦", "拿"), ("她来上课。", "上课", "来")):
            with self.subTest(text=text):
                turns = dialogue(text)
                out = analyze_dialogue(turns, {"mode": "candidate"})
                words = {surface(turns, e["predicate"]) for e in out["events"]}
                self.assertIn(head, words)
                self.assertNotIn(operator, words)
        for text, head in (("我想你了。", "想"), ("我给了他一本书。", "给"), ("他来了。", "来")):
            with self.subTest(text=text):
                turns = dialogue(text)
                out = decode_dialogue(turns, route="s90-engine")
                self.assertIn(head, [surface(turns, e["predicate"]) for e in out["events"]])

    def test_explicit_experiments_keep_their_own_boundaries(self):
        turns = dialogue("我想买花。", "吹干了吗？")
        for route in ("s90-engine-guard", "s90-engine-state", "s90-engine-consensus", "s90-engine-modal"):
            out = decode_dialogue(turns, route=route)
            self.assertFalse(out["diagnostics"]["errors"])
            self.assertNotIn("boundary_frames", out["diagnostics"])


class LocalRoles(TestCase):
    def test_explicit_roles_are_available_before_joint_selection(self):
        turns = dialogue("🌙小林昨晚失眠了。", "不是北站吗？")
        with patch.object(tracker, "resolve", wraps=tracker.resolve) as resolve:
            out = analyze_dialogue(turns, {"mode": "candidate"})
        self.assertEqual(project(out), project(decode_dialogue(turns, route="s90-engine")))
        self.assertFalse(out["diagnostics"]["errors"])
        proposed = {tuple(e["predicate"]): {a["role"]: a["span"] for a in e["arguments"]}
                    for e in resolve.call_args.args[1]}
        self.assertEqual(proposed[0, 6, 8]["experiencer"], [0, 2, 4])
        self.assertEqual(proposed[1, 0, 2]["location"], [1, 2, 4])
        roles = {tuple(e["predicate"]): {a["role"]: a["span"] for a in e["arguments"]}
                 for e in out["events"]}
        self.assertEqual(roles[0, 6, 8], {"experiencer": [0, 2, 4], "time": [0, 4, 6]})
        self.assertEqual(roles[1, 0, 2], {"location": [1, 2, 4]})
        self.assertTrue(out["diagnostics"]["frame_bindings"])
        self.assertFalse(any(e["memory_eligible"] for e in out["events"]))
        self.assertEqual(out["consumer_views"]["core"]["events"], out["events"])
        check_projection(out)
        self.assertEqual({tuple(a["span"]) for a in out["triples"]}, {tuple(e["span"]) for e in out["entities"]})
        for entity in out["entities"]:
            self.assertEqual(entity["text"], surface(turns, entity["span"]))
        for triple in out["triples"]:
            self.assertTrue(any(all(c[k] == triple[k] for k in ("role", "predicate", "span"))
                                for c in out["argument_candidates"]))

    def test_local_subject_does_not_swallow_embedded_or_pronominal_subjects(self):
        from s90_lanes.integration.bindings import _local

        for text, word in (("她失眠了。", "失眠"), ("小赵说他发烧了。", "发烧"),
                           ("我把花瓶打破了。", "破"), ("我让他生气了。", "生气")):
            with self.subTest(text=text):
                start = text.index(word)
                self.assertEqual(_local(dialogue(text), dict(span=[0, start, start + len(word)], evidence=[])), {})


class ReplyAlignment(TestCase):
    def test_fronted_topic_and_count_are_distinct(self):
        turns = dialogue("小李的报告你看过吗？", "扫了一眼。")
        turns[1]["speaker"] = "B"
        out = decode_dialogue(turns, route="s90-engine")
        reply = next(e for e in out["events"] if e["predicate"] == [1, 0, 1])
        self.assertEqual({a["role"]: a["span"] for a in reply["arguments"]},
                         {"theme": [0, 0, 5], "actor": [0, 5, 6]})
        self.assertFalse(reply["memory_eligible"])
        check_projection(out)

    def test_placement_reply_with_job_title_and_negative_continuation(self):
        turns = dialogue("🍴汤里怎么有葱？", "厨师加的，我没放。")
        turns[1]["speaker"] = "B"
        out = decode_dialogue(turns, route="s90-engine")
        answers = [e for e in out["events"] if e["predicate"][0] == 1]
        self.assertEqual([e["predicate"] for e in answers], [[1, 2, 3], [1, 7, 8]])
        for event in answers:
            self.assertEqual({a["role"]: a["span"] for a in event["arguments"] if a["span"][0] == 0},
                             {"location": [0, 2, 3], "theme": [0, 7, 8]})
            self.assertFalse(event["memory_eligible"])
        self.assertTrue(answers[-1]["negated"])
        check_projection(out)

    def test_no_pair_across_voicing_topic_change_or_explicit_patient(self):
        for question, reply, speakers in (("箱子里怎么有手套？", "小周放的。", "AA"),
                                            ("箱子里怎么有手套？", "换个话题，我没放。", "AB"),
                                            ("箱子里怎么有手套？", "我放了相机。", "AB"),
                                            ("小周说：箱子里怎么有手套？", "我没放。", "AB")):
            turns = dialogue(question, reply)
            turns[0]["speaker"], turns[1]["speaker"] = speakers
            result = decode_dialogue(turns, route="s90-engine")
            self.assertFalse(result["diagnostics"]["errors"])
            self.assertNotIn("placement_question", [t["reason"] for t in
                             result["diagnostics"].get("frame_bindings", [])])
