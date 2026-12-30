"""Public four-stage one-hop experiment and its failure boundaries."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result, validate_span
from s90_lanes.argument import transfer57
from s90_lanes.integration import api
from s90_lanes.joint import api as joint

BASE = "s90-engine-consensus"
SLOTS = "s90-engine-slots"
PLACE = "s90-engine-transfer"
CFG = dict(mode="candidate", state_subjects=True, subject_types=True,
           segment_consensus=True, history_transfer="postposition")


def exchange(text="我放的。", source="盘里怎么有青椒？"):
    return [dict(text=source, speaker="peer"), dict(text=text, speaker="user")]


def published(route, turns):
    out = decode_dialogue(turns, route=route)
    validate_result(out, turns)
    if out["diagnostics"]["errors"]:
        raise ValueError(out["diagnostics"]["errors"])
    return {k: v for k, v in out.items() if k != "elapsed_ms"}


class TransferRoute(TestCase):
    def test_public_route_embeds_shared_source_without_eligibility(self):
        for text, reason in (("我放的。", "speaker_assertion"), ("我没放。", "negation")):
            turns = exchange(text)
            out = published(PLACE, turns)
            info = out["diagnostics"]["history_transfer"]
            self.assertEqual(info["model_sha256"], transfer57.MODEL_SHA256)
            self.assertEqual((info["derived_emitted"], info["policy"]), (1, "postposition"))
            self.assertEqual(out["engine_version"], api.TRANSFER_VERSION)
            self.assertEqual(out["provenance"]["route"], PLACE)
            e = out["events"][-1]
            self.assertEqual(e["attribution"]["reason"], reason)
            self.assertEqual(e["negated"], text == "我没放。")
            self.assertFalse(e["memory_eligible"])
            self.assertFalse(out["consumer_views"]["life"]["events"])
            self.assertEqual({a["role"]: a["span"] for a in e["arguments"]},
                             {"theme": [0, 5, 7], "actor": [1, 0, 1], "location": [0, 0, 1]})
            self.assertTrue(all(a["provenance"] == out["provenance"] for a in out["triples"]))
            self.assertEqual(published(SLOTS, turns)["diagnostics"]["history_transfer"]["derived"], 0)

    def test_place_restrictions_and_revisions(self):
        for text in ("我买的。", "我放在柜台。", "她说：“我放的。”", "如果我放呢？"):
            out = published(PLACE, exchange(text))
            self.assertEqual(out["diagnostics"]["history_transfer"]["derived_emitted"], 0)
        rows = exchange() + [dict(speaker="user", text="我撤回上一句。")]
        old = next(e for e in published(PLACE, rows)["events"] if e["predicate"][0] == 1)
        self.assertTrue(old["retracted"])
        self.assertFalse(old["memory_eligible"])

    def test_no_config_coercion_or_untracked_transfer(self):
        for config in [dict(CFG, history_transfer=v) for v in (None, [], True, "none")] + [
                dict(CFG, subject_types=False), dict(CFG, segment_consensus=False)]:
            out = api.analyze_dialogue(exchange(), config)
            self.assertEqual(out["diagnostics"]["errors"]["config"], "invalid_history_transfer")
            self.assertEqual(out["events"], api.analyze_dialogue(exchange())["events"])
        with self.assertRaises(ContractError):
            joint.decode(exchange(), [], [], history_transfer="postposition")

    def test_shadow_and_artifact_corruption(self):
        rows = exchange()
        base = api.analyze_dialogue(rows)
        cfg = dict(CFG, mode="shadow")
        shadow = api.analyze_dialogue(rows, cfg)
        self.assertEqual(base["consumer_views"], shadow["consumer_views"])
        report = shadow["diagnostics"]["shadow"]
        self.assertEqual(report["history_transfer"]["derived_emitted"], 1)
        self.assertNotIn("青椒", json.dumps(report, ensure_ascii=False))
        with patch.object(transfer57, "MODEL_SHA256", "0" * 64):
            self.assertEqual(api.analyze_dialogue(rows, cfg)["diagnostics"]["shadow"]["status"], "FALLBACK")
            out = api.analyze_dialogue(rows, CFG)
            self.assertEqual(out["diagnostics"]["history_transfer"], {"status": "NOT_RUN"})
            self.assertFalse(any(e["memory_eligible"] for e in out["events"]))
            self.assertNotIn("history_transfer", published(BASE, rows)["diagnostics"])
            shadow = decode_dialogue(rows, shadow_routes=[PLACE])
            self.assertEqual(shadow["diagnostics"]["integration"]["shadows"][0]["status"], "NOT_RUN")

    def test_corrupted_publications_are_isolated(self):
        original = joint.decode
        for kind in ("score", "evidence", "count", "duplicate", "ineligible", "untrusted_field"):
            def altered(*args, **kw):
                out = original(*args, **kw)
                place = next(a for a in out["argument_candidates"] if transfer57._LOCATION in a["evidence"])
                if kind == "score":
                    place["confidence"] = .1
                elif kind == "evidence":
                    place["evidence"].pop()
                elif kind == "count":
                    out["diagnostics"]["history_transfer"]["derived"] = True
                elif kind == "untrusted_field":
                    out["diagnostics"]["history_transfer"]["extra"] = "青椒"
                elif kind == "duplicate":
                    out["triples"].append(out["triples"][-1])
                else:
                    out["events"][-1]["memory_eligible"] = True
                return out
            with self.subTest(kind=kind), patch.object(joint, "decode", side_effect=altered):
                out = api.analyze_dialogue(exchange(), CFG)
                self.assertEqual(out["diagnostics"]["errors"]["joint"], "ContractError")
                self.assertFalse(out["consumer_views"]["life"]["events"])

    def test_concurrent_routes_preserve_separate_diagnostics(self):
        rows = exchange()
        initial = deepcopy(rows)
        routes = [BASE, PLACE, SLOTS]
        before = {k: published(k, rows) for k in routes}
        with ThreadPoolExecutor(max_workers=5) as workers:
            outputs = list(workers.map(lambda r: published(r, rows), routes * 5))
        self.assertEqual(outputs, [before[k] for k in routes] * 5)
        self.assertEqual(initial, rows)

    def test_long_utf16_and_sparse_input(self):
        rows = [dict(text="好。", speaker="user")] * 48 + exchange(source="🍱里怎么有青椒？")
        for turns in (rows, [dict(text="……", speaker="user")]):
            out = published(PLACE, turns)
            for a in out["argument_candidates"]:
                validate_span(a["span"], turns)
                if transfer57._SLOT in a["evidence"]:
                    self.assertIn(a["predicate"][0] - a["span"][0], range(1, 5))
