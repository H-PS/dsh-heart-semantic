"""Only an unambiguous report can carry an upstream source across turns."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration import predict, project_decoded, proposition
from .test_history import dialogue


class HistoricalSources(TestCase):
    def test_conflicting_link_cannot_fall_through_to_the_nearest_name(self):
        turns = dialogue("小周买了书。", "🍂小许买了花瓶。", "她说自己没买票。", "小陈来了。")
        baseline = decode_dialogue(turns, route="external_b")
        mention = [2, 0, 1]
        aligned = dict(source="reported", quoted=True, source_span=[1, 2, 4], reporter_mention=mention)
        for conflict in (dict(source_span=[0, 0, 2]), dict(source_span=[1, 6, 8]),
                         dict(source_span=[3, 0, 2]), dict(reporter_mention=[2, 2, 4]),
                         dict(quoted=False), dict(source="speaker"), dict(ambiguous_source=True),
                         dict(attribution={"claim_source": "speaker"})):
            with self.subTest(conflict=conflict):
                raw = deepcopy(baseline)
                claim = next(e for e in raw["events"] if e["predicate"][0] == 2 and e["lemma"] == "买")
                claim.update(aligned)
                claim.update(conflict)
                before = deepcopy(raw)
                supplied = project_decoded(turns, raw)
                self.assertEqual(raw, before)
                with patch.object(proposition, "decode_dialogue", return_value=deepcopy(raw)) as backend:
                    direct = predict(turns)
                    backend.assert_called_once_with(turns, route="external_b")
                for result in (supplied, direct):
                    out = next(e for e in result["events"] if e["predicate"] == claim["predicate"])
                    self.assertEqual(out["source_span"], mention)
                    self.assertIs(out["ambiguous_source"], True)
                    reporter, = out["support"]["sources"]
                    self.assertEqual(reporter["span"], mention)
                    self.assertNotIn("antecedent", reporter)
                    self.assertNotIn("antecedent", out["support"]["subject"])
                    self.assertFalse(out["memory_eligible"])
                    self.assertEqual(project(result)["triples"], project(raw)["triples"])
                    check_projection(project(result))
                self.assertEqual(project(direct), project(supplied))

    def test_question_alignment_must_agree_with_the_supplied_owner(self):
        turns = dialogue("🌿小陈买了花瓶。", "也买了茶吗？", "他说自己没买。")
        turns[1]["speaker"] = "B"
        raw = decode_dialogue(turns, route="external_b")
        answer = raw["events"][-1]
        answer.update(source="reported", quoted=True, reporter_mention=[2, 0, 1])
        for owner, expected in (([1, 3, 4], None), ([0, 6, 8], None),
                                ([0, 2, 4], [0, 2, 4]), ([2, 0, 1], [0, 2, 4])):
            with self.subTest(owner=owner):
                answer["source_span"] = owner
                result = project_decoded(turns, raw)
                out = result["events"][-1]
                reporter, = out["support"]["sources"]
                self.assertEqual(out["source_span"], expected or [2, 0, 1])
                self.assertEqual(reporter.get("antecedent"), expected)
                self.assertEqual(reporter.get("question"), [1, 1, 2] if expected else None)
                self.assertEqual(out["support"]["subject"].get("antecedent"), expected)
                self.assertTrue(out["negated"] and out["quoted"])
                self.assertFalse(out["memory_eligible"])
                repeated = project_decoded(turns, result)
                self.assertEqual(project(result), project(repeated))
                self.assertEqual(repeated["events"][-1]["support"]["subject"], out["support"]["subject"])

    def test_conflicted_person_or_question_cannot_license_a_new_link(self):
        turns = dialogue("🌿小陈买了花瓶。", "也买了茶吗？", "他说自己没买。")
        turns[1]["speaker"] = "B"
        baseline = decode_dialogue(turns, route="external_b")
        for target, change in ((0, dict(ambiguous_source=True)), (1, dict(ambiguous_source=True)),
                               (0, dict(source_span=[0, 6, 8])), (1, dict(source_span=[0, 2, 4])),
                               (0, dict(attribution={"claim_source": "reported_other"})),
                               (0, dict(speaker="B")), (0, dict(retracted=True))):
            with self.subTest(target=target, change=change):
                raw = deepcopy(baseline)
                raw["events"][target].update(change)
                raw["events"][-1].update(source="reported", quoted=True, source_span=[0, 2, 4],
                                         reporter_mention=[2, 0, 1])
                raw["events"].reverse()
                out = project_decoded(turns, raw)
                for result in (out, project_decoded(turns, out)):
                    answer = result["events"][0]
                    self.assertEqual(answer["source_span"], [2, 0, 1])
                    self.assertNotIn("antecedent", answer["support"]["sources"][0])
                    self.assertNotIn("antecedent", answer["support"]["subject"])
                    self.assertEqual(project(result)["events"][0]["arguments"], project(raw)["events"][0]["arguments"])
                    self.assertFalse(any(e["memory_eligible"] for e in result["events"]))

    def test_reporter_conflict_preserves_an_explicit_name_and_selected_role(self):
        for name, mention in (("她", [2, 0, 1]), ("小唐", [2, 0, 2])):
            turns = dialogue("小林买了书。", "🌿小许买了花瓶。", f"{name}说自己没买票。")
            raw = decode_dialogue(turns, route="external_b")
            claim = raw["events"][-1]
            claim.update(source="reported", quoted=True, source_span=[1, 2, 4], reporter_mention=mention)
            if name == "她":
                # The selected reflexive already points to a different person.
                actor = next(a for a in claim["arguments"] if a["role"] == "actor")
                actor.update(mention_span=actor["span"], span=[0, 0, 2])
                for triple in raw["triples"]:
                    if triple["predicate"] == claim["predicate"] and triple["role"] == "actor":
                        triple["span"] = actor["span"]
            with self.subTest(name=name):
                result = project_decoded(turns, raw)
                out = result["events"][-1]
                self.assertEqual(out["source_span"], mention)
                self.assertIs(out.get("ambiguous_source"), True)
                self.assertNotIn("antecedent", out["support"]["sources"][0])
                self.assertNotIn("antecedent", out["support"]["subject"])
                self.assertEqual(project(result)["triples"], project(raw)["triples"])
                self.assertFalse(out["memory_eligible"])

    def test_verified_origin_survives_a_second_report_but_not_a_competing_person(self):
        for middle, expected in (("她说自己买了茶。", [0, 2, 4]), ("她说小吴买了茶。", None),
                                 ("他说自己买了茶。", None), ("她没说自己买了茶。", None),
                                 ("她说我买了茶。", None), ("小吴买了茶。", None)):
            with self.subTest(middle=middle):
                turns = dialogue("🌿小许买了花瓶。", middle, "她说自己没买票。")
                raw = decode_dialogue(turns, route="external_b")
                last = raw["events"][-1]
                self.assertEqual(last["predicate"][0], 2)
                last.update(source="reported", quoted=True, source_span=[0, 2, 4], reporter_mention=[2, 0, 1])
                out = project_decoded(turns, raw)
                for result in (out, project_decoded(turns, out)):
                    event = result["events"][-1]
                    self.assertEqual(event["source_span"], expected or [2, 0, 1])
                    source, = event["support"]["sources"]
                    self.assertEqual(source["span"], [2, 0, 1])
                    self.assertEqual(source.get("antecedent"), expected)
                    self.assertEqual(event["support"]["subject"].get("antecedent"), expected)
                    self.assertFalse(event["memory_eligible"])
                    check_projection(project(result))

    def test_answer_selects_the_question_with_the_same_object(self):
        turns = dialogue("🍂小许昨晚失眠了。", "又喝茶了？", "她说没有。")
        turns[1]["speaker"] = "B"
        raw = decode_dialogue(turns, route="s90-engine")
        self.assertGreater(len([e for e in raw["events"] if e["predicate"][0] == 1]), 1)
        raw.pop("consumer_views")
        for aligned in (False, True):
            with self.subTest(aligned=aligned):
                incoming = deepcopy(raw)
                if aligned:
                    incoming["events"][-1].update(source_span=[0, 2, 4], reporter_mention=[2, 0, 1])
                incoming["events"].reverse()
                snapshot = deepcopy(incoming)
                result = project_decoded(turns, incoming)
                self.assertEqual(incoming, snapshot)
                answer = result["events"][0]
                self.assertEqual(answer["source_span"], [0, 2, 4])
                reporter, = answer["support"]["sources"]
                self.assertEqual(reporter["span"], [2, 0, 1])
                self.assertEqual(reporter["antecedent"], [0, 2, 4])
                self.assertEqual(reporter["question"], [1, 1, 2])
                self.assertEqual(reporter.get("basis"), "upstream_reporter" if aligned else None)
                self.assertTrue(answer["negated"] and answer["quoted"])
                self.assertFalse(answer["memory_eligible"])
                expected = [dict(a, status="not_asserted") for a in raw["events"][-1]["arguments"]]
                self.assertEqual(answer["arguments"], expected)
                check_projection(project(result))

    def test_verified_reporter_survives_an_acknowledgement(self):
        turns = dialogue("🍵小许买了花瓶。", "嗯。", "她说我买了茶。")
        turns[1]["speaker"] = "B"
        raw = decode_dialogue(turns, route="s90-engine-modal")
        claim = raw["events"][-1]
        self.assertTrue(claim["quoted"])
        claim.update(source_span=[0, 2, 4], reporter_mention=[2, 0, 1])
        out = project_decoded(turns, raw)["events"][-1]
        self.assertEqual(out["source_span"], [0, 2, 4])
        self.assertEqual(out["support"]["sources"][0]["span"], [2, 0, 1])
        self.assertEqual(out["support"]["subject"]["span"], [2, 2, 3])
        self.assertFalse(out["memory_eligible"])

    def test_alignment_needs_a_live_person_and_expires_with_history(self):
        for distance, owner, ambiguous, expected in (
                (49, [0, 0, 2], False, [0, 0, 2]), (50, [0, 0, 2], False, None),
                (2, [0, 4, 6], False, None), (2, [0, 0, 2], True, None),
                (2, [3, 0, 2], False, None)):
            with self.subTest(distance=distance, owner=owner, ambiguous=ambiguous):
                turns = dialogue("小许买了花瓶。", *(["嗯。"] * (distance - 1)), "她说我买了茶。", "小陈来了。")
                raw = decode_dialogue(turns, route="s90-engine-modal")
                claim = next(e for e in raw["events"] if e["predicate"] == [distance, 3, 4])
                mention = [distance, 0, 1]
                claim.update(source_span=owner, reporter_mention=mention, ambiguous_source=ambiguous)
                out = project_decoded(turns, raw)
                answer = next(e for e in out["events"] if e["predicate"] == claim["predicate"])
                self.assertEqual(answer["source_span"], expected or mention)
                self.assertEqual(answer["support"]["sources"][0].get("antecedent"), expected)
                self.assertFalse(answer["memory_eligible"])

    def test_stale_evidence_never_overrides_a_name_or_removes_a_boundary(self):
        for middle, report, mention, expected in (
                ("嗯。", "小唐说我买了茶。", [2, 0, 2], [2, 0, 2]),
                ("换个话题。", "她说我买了茶。", [2, 0, 1], [2, 0, 1]),
                ("嗯。", "她说我买了茶。", [2, 2, 3], [2, 0, 1]),
                ("嗯。", "她没说我买了茶。", [2, 0, 1], None)):
            with self.subTest(middle=middle, report=report, mention=mention):
                turns = dialogue("小许买了花瓶。", middle, report)
                raw = decode_dialogue(turns, route="s90-engine-modal")
                claim = raw["events"][-1]
                claim.update(source_span=[0, 0, 2], reporter_mention=mention)
                out = project_decoded(turns, raw)["events"][-1]
                self.assertEqual(out.get("source_span"), expected)
                self.assertFalse(out["memory_eligible"])
