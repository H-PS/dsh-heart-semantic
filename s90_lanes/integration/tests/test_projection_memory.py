"""Public upstream-to-projection controls for attribution and personal claims."""
from copy import deepcopy
from functools import partial
from unittest import TestCase

from s90_integrated.decoder import decode_dialogue
from s90_lanes import joint
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration import project_decoded
from .test_history import dialogue


class ProjectionPanel(TestCase):
    def test_engine_dev(self):
        rows = read_rows("dev")
        self.assertEqual(len(rows), 80)
        self._compare(rows, "s90-engine", partial(decode_dialogue, route="s90-engine"))
        # The separate role lane exports this entry point in the merged tree.
        if hasattr(joint, "bind_roles"):
            self._compare(rows, "joint-evidence-aligned", joint.bind_roles)

    def _compare(self, rows, route, decode):
        before, after = [], []
        matched_grants = 0
        for row in rows:
            turns = row["turns"]
            raw = decode(turns)
            self.assertEqual(raw["diagnostics"]["route"], route)
            if route == "s90-engine":
                self.assertFalse(raw["diagnostics"]["errors"])
            else:
                self.assertFalse(raw["diagnostics"].get("errors"))
            before.append(project(raw))
            out = project_decoded(turns, raw)
            after.append(project(out))
            check_projection(after[-1])
            self.assertEqual([e["predicate"] for e in raw["events"]], [e["predicate"] for e in out["events"]])
            gold = {tuple(e["predicate"]): e for e in row["gold"]["events"]}
            for prior, event in zip(before[-1]["events"], after[-1]["events"], strict=True):
                target = gold.get(tuple(event["predicate"]))
                if event["memory_eligible"]:
                    self.assertIs(prior.get("memory_eligible"), True)
                if target and target["memory_eligible"] and prior.get("memory_eligible") is True:
                    matched_grants += 1
                    self.assertIs(event["memory_eligible"], True)
                if target and "source_span" in target:
                    self.assertEqual(event.get("source_span"), target["source_span"])
        self.assertGreater(matched_grants, 0)
        base, candidate = (score_all(rows, side) for side in (before, after))
        print(route, "confirmed positives", matched_grants, {field: (base[field], candidate[field]) for field in
               ("role_f1", "refused", "attribute_misses", "source_span_accuracy")})
        self.assertEqual(base["refused"], candidate["refused"])
        self.assertGreaterEqual(candidate["role_f1"], base["role_f1"])
        self.assertEqual(candidate["source_span_accuracy"], 1.0)
        self.assertLessEqual(candidate["attribute_misses"]["memory_eligible"],
                             base["attribute_misses"]["memory_eligible"])


class PriorClaims(TestCase):
    def test_reconstructed_completion_cannot_replace_missing_upstream_factuality(self):
        turns = dialogue("我买了花瓶。")
        raw = decode_dialogue(turns, route="s90-engine")
        prior, = raw["events"]
        self.assertIs(prior["memory_eligible"], True)
        prior.pop("factuality")
        event, = project_decoded(turns, raw)["events"]
        self.assertEqual(event["support"]["stance"], "affirmed")
        self.assertFalse(event["memory_eligible"])
        self.assertNotIn("factuality", prior)

    def test_eligible_personal_events_require_original_and_projected_support(self):
        for line, predicate in (("🌿昨天我买了茶。", [0, 5, 6]), ("我买了花瓶。", [0, 1, 2]),
                                ("去年我在河堤跑步，扭伤了脚踝。", [0, 6, 8]), ("对，我说反了。", [0, 3, 5])):
            with self.subTest(line=line):
                turns = dialogue(line)
                raw = decode_dialogue(turns, route="s90-engine")
                prior = next(e for e in raw["events"] if e["predicate"] == predicate)
                self.assertIs(prior["memory_eligible"], True)
                before = deepcopy(raw["events"])
                out = project_decoded(turns, raw)
                self.assertEqual(raw["events"], before)
                event = next(e for e in out["events"] if e["predicate"] == predicate)
                self.assertIs(event["memory_eligible"], True)
                self.assertIs(event["unresolved"], False)
                self.assertEqual(event["support"]["stance"], "affirmed")
                self.assertEqual(event["support"]["subject"]["relation"], "self")
                self.assertEqual(out["diagnostics"]["memory_eligible_events"], 1)
                check_projection(project(out))

    def test_neither_a_grant_alone_nor_a_local_assertion_alone_is_sufficient(self):
        turns = dialogue("昨天我买了茶。")
        raw = decode_dialogue(turns, route="s90-engine")
        raw.pop("consumer_views")
        self.assertIs(raw["events"][0]["memory_eligible"], True)
        for change in ({"memory_eligible": False}, {"memory_eligible": 1}, {"unresolved": True},
                       {"source": "unknown"}, {"factuality": "possible"}, {"status": "unknown"},
                       {"ambiguous_source": True}, {"ambiguous": True}, {"alternatives": ["undecided"]},
                       {"retracted": True}, {"revision_provenance": {}},
                       {"negated": True}, {"hypothetical": True}, {"quoted": True},
                       {"source_span": [0, 2, 3]}, {"attribution": {}}, {"speaker": "B"}):
            with self.subTest(change=change):
                incoming = deepcopy(raw)
                incoming["events"][0].update(change)
                self.assertFalse(project_decoded(turns, incoming)["events"][0]["memory_eligible"])
        for key in ("memory_eligible", "unresolved", "attribution", "quoted", "factuality"):
            with self.subTest(missing=key):
                incoming = deepcopy(raw)
                incoming["events"][0].pop(key)
                self.assertFalse(project_decoded(turns, incoming)["events"][0]["memory_eligible"])
        for change in ({"status": "unknown"}, {"unresolved": True}, {"speaker": "B"}):
            incoming = deepcopy(raw)
            incoming["events"][0]["arguments"][0].update(change)
            self.assertFalse(project_decoded(turns, incoming)["events"][0]["memory_eligible"])
        raw["diagnostics"]["errors"] = {"argument": "unavailable"}
        self.assertFalse(project_decoded(turns, raw)["events"][0]["memory_eligible"])

    def test_aspect_recovery_retains_an_independently_supported_assertion(self):
        turns = dialogue("🌿昨天我买了茶。")
        raw = decode_dialogue(turns, route="s90-engine")
        event, = raw["events"]
        event["attribution"]["cues"].pop("aspect")
        out = project_decoded(turns, raw)
        self.assertEqual(out["diagnostics"]["recovered_aspects"], [event["predicate"]])
        self.assertTrue(out["events"][0]["memory_eligible"])
        self.assertNotIn("aspect", event["attribution"]["cues"])

    def test_uncertain_cancellation_suspends_permission_without_retracting_the_claim(self):
        turns = dialogue("我订了船票。", "取消吗？")
        raw = decode_dialogue(turns[:1], route="s90-engine")
        self.assertTrue(raw["events"][0]["memory_eligible"])
        for speaker, expected in (("A", False), ("B", True)):
            turns[1]["speaker"] = speaker
            out = project_decoded(turns, raw)
            self.assertEqual(out["events"][0]["status"], "asserted")
            self.assertIs(out["events"][0]["memory_eligible"], expected)
            self.assertEqual(out["diagnostics"]["memory_eligible_events"], int(expected))

    def test_later_repairs_and_rebinding_invalidate_the_original_permission(self):
        for suffix in ("我撤回上一句。", "说错了，是相机。", "不是花瓶，是水杯。"):
            with self.subTest(suffix=suffix):
                turns = dialogue("我买了花瓶。", suffix)
                raw = decode_dialogue(turns[:1], route="s90-engine")
                self.assertTrue(raw["events"][0]["memory_eligible"])
                out = project_decoded(turns, raw)
                self.assertFalse(out["events"][0]["memory_eligible"])
                self.assertEqual(out["events"][0]["support"]["stance"], "withdrawn")
        turns = dialogue("小蓝昨晚发烧了。", "我给她买了药。")
        raw = decode_dialogue(turns, route="s90-engine-modal")
        # Model a local-only selection. The earlier mention will add a
        # beneficiary when both frames are passed to the history layer.
        claim = raw["events"][-1]
        claim.update(memory_eligible=True, status="asserted", unresolved=False)
        claim["arguments"] = [dict(a, status="asserted") for a in claim["arguments"] if a["role"] != "recipient"]
        raw["triples"] = [a for a in raw["triples"] if a["role"] != "recipient"]
        local = dict(raw, events=[claim], triples=[a for a in raw["triples"] if a["predicate"] == claim["predicate"]])
        self.assertTrue(project_decoded(turns, local)["events"][0]["memory_eligible"])
        out = project_decoded(turns, raw)
        self.assertIn("beneficiary", [c["reason"] for c in out["diagnostics"]["history"]])
        self.assertFalse(any(e["memory_eligible"] for e in out["events"]))

    def test_upstream_confidence_cannot_authorize_reports_or_non_actual_claims(self):
        for lines in (("小吴说：", "昨天我买了茶。"), ("昨天我买了茶。", "上一句是小陈说的。"),
                      ("我可能买了花瓶。",), ("我没买花瓶。",), ("我明天去北京。",),
                      ("如果我买了花瓶。",), ("我买了花瓶吗？",), ("昨天他买了茶。",)):
            with self.subTest(lines=lines):
                turns = dialogue(*lines)
                raw = decode_dialogue(turns, route="s90-engine")
                self.assertTrue(raw["events"])
                for event in raw["events"]:
                    event.update(memory_eligible=True, unresolved=False, status="asserted",
                                 factuality="asserted", source="speaker", negated=False, hypothetical=False,
                                 quoted=False)
                    for arg in event["arguments"]:
                        arg["status"] = "asserted"
                self.assertFalse(any(e["memory_eligible"] for e in project_decoded(turns, raw)["events"]))
