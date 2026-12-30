"""Source-bound speech repairs through the tracker, joint decoder and shadow."""
from copy import deepcopy
from unittest import TestCase

from s90_lanes.crossturn.api import resolve
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.integration.association import compare_association
from s90_lanes.integration.tests.test_association import row
from s90_lanes.joint.api import decode


def dialogue(*texts):
    return [dict(speaker="A", text=text) for text in texts]


def event(turn, end=5):
    return dict(predicate=[turn, 1, 2], roles=dict(actor=[turn, 0, 1], theme=[turn, 3, end]))


def analyze(turns, guard=False):
    result = analyze_dialogue(turns, dict(mode="candidate", bio_guard=guard, self_speaker="A"))
    if result["diagnostics"]["selected"] != "candidate":
        raise AssertionError(result["diagnostics"]["stages"])
    return result


class RepairTests(TestCase):
    def test_speech_marker_is_not_a_competing_actor_or_an_experience(self):
        turns = dialogue("我买了茶杯。", "我说错了，我买了花瓶。")
        for guard in (False, True):
            result = analyze(turns, guard)
            self.assertEqual([item["predicate"] for item in result["consumer_views"]["life"]["events"]],
                             [[1, 6, 7]])
            self.assertTrue(any(arg["span"] == [1, 0, 1] and arg["predicate"] == [1, 6, 7]
                                for arg in result["argument_candidates"]))
            self.assertTrue(all(not item["memory_eligible"] for item in result["events"]
                                if item["predicate"] != [1, 6, 7]))

    def test_relative_edit_requires_the_original_message_and_full_cue(self):
        turns = dialogue("我买了茶杯。", "我买了花瓶。", "我撤回上一句。")
        context = resolve(turns, [event(0), event(1)])
        candidates = [dict(predicate=event(turn)["predicate"], confidence=.99) for turn in (0, 1)]
        for change in (dict(predicate=[0, 1, 2]), dict(span=[2, 1, 2]), dict(type="cancel"),
                       dict(target=dict(original=[1, 3, 5], mention=[2, 1, 3]))):
            invalid = deepcopy(context)
            invalid["revisions"][0].update(change)
            frames = decode(turns, candidates, [], invalid)["events"]
            self.assertEqual(len(frames), 2)
            self.assertFalse(any("revision_provenance" in frame for frame in frames))

    def test_retraction_does_not_assert_a_negated_replacement(self):
        turns = dialogue("我买了茶杯。", "我撤回上一句，我没买。")
        for guard in (False, True):
            result = analyze(turns, guard)
            original = next(item for item in result["events"] if item["predicate"] == [0, 1, 2])
            self.assertTrue(original.get("retracted"))
            self.assertFalse(original.get("cancelled") or original["negated"] or original["memory_eligible"])
            self.assertEqual(original["factuality"], "not_asserted")
            self.assertFalse(result["consumer_views"]["life"]["events"])
        tracker = resolve(turns, [event(0), dict(predicate=[1, 9, 10], roles=dict(actor=[1, 7, 8]))])
        replacement = tracker["events"][-1]
        self.assertFalse(replacement["memory_eligible"])
        self.assertNotEqual(replacement["factuality"], "asserted")

    def test_speaker_subject_and_quoted_controls_are_distinct(self):
        for control in ("你说错了。", "我朋友口误。", "我没说错。", "如果我说错了，就提醒我。",
                        "撤回上一句吗？", "我撤回申请。", "他说：‘说错了。’", "她收回上一句。",
                        "收回上一个包裹。", "我说错话了。", "我说错了这个名字。", "口误会很麻烦。"):
            with self.subTest(control=control):
                self.assertFalse(resolve(dialogue("我买了茶杯。", control), [event(0)])["revisions"])
        turns = dialogue("我买了茶杯。", "撤回上一句。")
        turns[-1]["speaker"] = "B"
        self.assertFalse(resolve(turns, [event(0)])["revisions"])
        turns.append(dict(speaker="A", text="撤回上一句。"))
        self.assertFalse(resolve(turns, [event(0)])["revisions"])

    def test_implicit_edit_stays_in_focus_and_cannot_consume_older_claims(self):
        turns = dialogue("我买了茶杯。", "我买了香皂。", "谁买的？", "口误，是小林。", "口误，是小林。")
        turns[2]["speaker"] = "B"
        revisions = resolve(turns, [event(0), event(1)])["revisions"]
        self.assertEqual([(item["predicate"], item["turn"]) for item in revisions], [([1, 1, 2], 3)])
        turns[2]["text"] = "换个话题，谁买的？"
        self.assertFalse(resolve(turns, [event(0), event(1)])["revisions"])
        turns = dialogue("我买了茶杯。", "好。", "我说错了。")
        self.assertFalse(resolve(turns, [event(0)])["revisions"])

    def test_previous_sentence_is_narrower_than_a_message(self):
        turns = dialogue("我买了茶杯。我买了香皂。", "收回上句话。")
        second = dict(predicate=[0, 7, 8], roles=dict(actor=[0, 6, 7], theme=[0, 9, 11]))
        revisions = resolve(turns, [event(0), second])["revisions"]
        self.assertEqual([item["predicate"] for item in revisions], [[0, 7, 8]])
        turns[-1]["text"] = "我撤回上一条消息。"
        revisions = resolve(turns, [event(0), second])["revisions"]
        self.assertEqual(len(revisions), 2)
        self.assertFalse(any(item.get("pending") for item in revisions))
        turns[-1]["text"] = "我说错了。"
        revisions = resolve(turns, [event(0), second])["revisions"]
        self.assertEqual(len(revisions), 2)
        self.assertTrue(all(item["pending"] for item in revisions))

    def test_named_edits_require_exact_argument_and_survive_eviction(self):
        for distance in (49, 50):
            turns = dialogue("我借了🍐箱。", "我买了茶杯。", "我买了香皂。", *(["好。"] * (distance - 3)),
                             "刚才说错了，🍐箱是自己的。")
            seeds = [event(0, 6), event(1), event(2)]
            context = resolve(turns, seeds, max_events=2)
            self.assertEqual(len(context["revisions"]), int(distance == 49))
            if distance == 49:
                revision, = context["revisions"]
                self.assertEqual(revision["predicate"], [0, 1, 2])
                self.assertEqual(revision["target"], dict(original=[0, 3, 6], mention=[49, 6, 9]))
                candidate = dict(predicate=[0, 1, 2], confidence=.99)
                arguments = [dict(candidate, role=role, span=span) for role, span in seeds[0]["roles"].items()]
                original, = decode(turns, [candidate], arguments, context)["events"]
                self.assertTrue(original.get("retracted"))
                for key in ("mention", "original"):
                    bad = deepcopy(context)
                    bad["revisions"][0]["target"][key][1] -= 1
                    original, = decode(turns, [candidate], arguments, bad)["events"]
                    self.assertNotIn("revision_provenance", original)
            turns[-1]["text"] = "刚才说错了，红🍐箱是自己的。"
            self.assertFalse(resolve(turns, seeds)["revisions"])

    def test_namesakes_suspend_usage_and_never_confirm(self):
        turns = dialogue("我借了茶杯。", "我买了茶杯。", "说错了，茶杯是自己的。")
        previous = [item for item in analyze(turns)["events"] if item["predicate"][0] < 2]
        self.assertEqual(len(previous), 2)
        for item in previous:
            self.assertFalse(item["revision_provenance"]["confirmed"])
            self.assertFalse(item["memory_eligible"] or item.get("retracted"))
            self.assertEqual(item["factuality"], "asserted")

    def test_pas_cannot_recall_retracted_material_but_keeps_unrelated_support(self):
        rows = [row(str(index), text, allow_context=True) for index, text in enumerate(
                ("我买了花茶。", "我买了花茶。", "撤回上一句。", "我喝了花茶。"))]
        output = compare_association(rows, scope="local", self_speaker="A")
        self.assertTrue(output["healthy"])
        for name, arm in output["arms"].items():
            self.assertEqual([item["turn"] for item in arm["context"]], [0], name)
