from math import log
import unittest

from s90_integrated.schema import utf16_offsets, validate_span

from .readings import LIMIT, Reading, assignments, local_readings
from .spans import Dialogue, Frame, Proposal


def analyse(text, predicate):
    offsets = utf16_offsets(text)
    start = text.index(predicate)
    key = (0, offsets[start], offsets[start + len(predicate)])
    turns = [dict(speaker="A", text=text)]
    frame = Frame(Dialogue(turns, [dict(span=key)]), key)
    readings = local_readings(frame)
    for item in frame.options.values():
        validate_span(item.span, turns)
        _, lo, hi = item.span
        assert text.encode("utf-16-le")[lo*2:hi*2].decode("utf-16-le") == item.surface
    return frame, readings


def roles(reading):
    return {a.role: a.surface for a in reading.arguments}


class LocalReadings(unittest.TestCase):
    def test_patient_and_agent_are_competing_readings_of_the_same_span(self):
        frame, readings = analyse("🎈花瓶碎了。", "碎")
        self.assertEqual(roles(readings[0]), {"theme": "花瓶"})
        self.assertIn({"actor": "花瓶"}, list(map(roles, readings)))
        self.assertEqual(frame.options["actor", (0, 2, 4)].prior, .74)
        self.assertIn({}, list(map(roles, readings)))

    def test_patient_analysis_depends_on_other_slots(self):
        _, readings = analyse("弟弟把花瓶打碎了。", "打碎")
        self.assertEqual(roles(readings[0]), {"actor": "弟弟", "theme": "花瓶"})
        _, passive = analyse("花瓶被弟弟打碎了。", "打碎")
        self.assertEqual(roles(passive[0]), roles(readings[0]))

    def test_result_gets_support_from_patient(self):
        _, readings = analyse("🎈小王把纸折成船。", "折")
        self.assertEqual(roles(readings[0]), dict(actor="小王", theme="纸", result="船"))
        indexed = {frozenset(roles(r)): r.score for r in readings}
        self.assertGreater(indexed[frozenset(["theme", "result"])],
                           indexed[frozenset(["theme"])] + indexed[frozenset(["result"])])

    def test_subject_type_and_existential_location(self):
        _, readings = analyse("🎈小安昨晚感冒了。", "感冒")
        self.assertEqual(roles(readings[0]), dict(experiencer="小安", time="昨晚"))
        _, readings = analyse("院子里怎么有猫？", "有")
        self.assertEqual(roles(readings[0]), dict(location="院子", theme="猫"))

    def test_short_time_marker_may_end_a_personal_name(self):
        for prefix, expected in [
                ("🎈小刚", dict(actor="小刚")),
                ("昨天阿刚", dict(actor="阿刚", time="昨天")),
                ("小刚刚", dict(actor="小刚", time="刚")),
                ("小刚刚刚", dict(actor="小刚", time="刚刚")),
                ("小刚昨天", dict(actor="小刚", time="昨天")),
                ("小林刚", dict(actor="小林", time="刚")),
                ("我刚才", dict(actor="我", time="刚才"))]:
            with self.subTest(prefix=prefix):
                _, readings = analyse(prefix + "带了相机。", "带")
                self.assertEqual(roles(readings[0]), dict(expected, theme="相机"))

    def test_whole_dative_or_split_and_disjoint(self):
        frame, readings = analyse("小兰送小雨一本书。", "送")
        self.assertEqual(roles(readings[0]), dict(actor="小兰", recipient="小雨", theme="一本书"))
        self.assertTrue(any(a.surface == "小雨一本书" for a in frame.options.values()))
        for reading in readings:
            items = reading.arguments
            self.assertEqual(len(items), len(roles(reading)))
            for i, left in enumerate(items):
                for right in items[i+1:]:
                    self.assertTrue(left.span[2] <= right.span[1] or right.span[2] <= left.span[1])

    def test_bounded_and_nullable(self):
        _, readings = analyse("小刘今天在家用刷子把纸刷成蓝色。", "刷成")
        self.assertLessEqual(len(readings), 16)
        self.assertIn({}, list(map(roles, readings)))
        _, empty = analyse("跳！", "跳")
        self.assertEqual([roles(r) for r in empty], [{}])

    def test_wide_slot_matches_full_expansion_including_ties_and_late_winner(self):
        predicate = (1, 100, 101)
        actor = Proposal(predicate, "actor", (1, 0, 2), "subject", .91, "", "小陶")
        result = Proposal(predicate, "result", (1, 101, 103), "postposition", .94, "成", "纸船")
        themes = [Proposal(predicate, "theme", (1, i, i + 1), "fronted", .8, "", "纸")
                  for i in range(90)]
        # The first two alternatives overlap the actor. A late candidate
        # at the same offset on an earlier turn must still beat all ties.
        last = Proposal(predicate, "theme", (0, 0, 1), "fronted", .95, "", "布")
        themes.append(last)
        prefixes = assignments([actor, result])
        expanded = list(prefixes)
        for chosen, score in prefixes:
            for item in themes:
                if actor in chosen and item.span[0] == 1 and item.span[1] < 2:
                    continue
                gain = log(item.prior / (1 - item.prior))
                # With a result, adding the patient moves coupling from -1 to +1.
                expanded.append(Reading(chosen + (item,), score + gain + (2 if result in chosen else 0)))
        expanded.sort(key=lambda r: -r.score)
        expected = expanded[:LIMIT - 1] + [Reading((), 0.)]
        actual = assignments([actor, result, *themes])
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].arguments, (actor, result, last))
