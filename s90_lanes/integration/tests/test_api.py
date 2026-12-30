from __future__ import annotations

import json
import unittest
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from s90_integrated.schema import SCHEMA, validate_result, validate_span
from s90_lanes.integration import analyze_dialogue
from s90_lanes.integration.api import ENGINE_VERSION

TURNS = [{"speaker": "user", "text": "🎈我喜欢小花。"},
         {"speaker": "peer", "text": "我担心小花。"}]
P = [0, 3, 5]
SELF = [0, 2, 3]
THEME = [0, 5, 7]


def event(**kw):
    frame = dict(id="e0", predicate=P, kind="mental", source="speaker",
                 factuality="asserted", memory_eligible=True, unresolved=False,
                 status="asserted", confidence=.92, provenance={"route": "test"},
                 arguments=[dict(role="experiencer", span=SELF), dict(role="theme", span=THEME)])
    return dict(frame, **kw)


def result(*events):
    return dict(schema=SCHEMA, events=list(events), candidates=[], entities=[], triples=[],
                argument_candidates=[], diagnostics={"route": "test"})


def lanes(**functions):
    modules = {f"s90_lanes.{name}.api": SimpleNamespace(**{func: callback})
               for name, (func, callback) in functions.items()}
    # Cover importlib's real resolution without patching unrelated imports.
    return patch.dict("sys.modules", {f"s90_lanes.{n}.api": modules.get(f"s90_lanes.{n}.api")
                                       for n in ("predicate", "argument", "crossturn", "joint")})


def decode_with(payload, config=None, *, turns=TURNS):
    config = dict(config or {})
    config.setdefault("mode", "joint")
    with lanes(predicate=("predict_candidates", lambda turns: []),
               argument=("predict_arguments", lambda turns, candidates: []),
               crossturn=("resolve", lambda turns, events: dict(events=[], entities=[], diagnostics={})),
               joint=("decode", lambda *args, **kwargs: deepcopy(payload))):
        return analyze_dialogue(turns, config)


class PipelineTests(unittest.TestCase):
    def test_degraded_route_cannot_grant_personal_memory(self):
        payload = result(event())
        payload["diagnostics"]["memory_eligible_events"] = 1
        with lanes(predicate=("predict_candidates", lambda turns: []),
                   argument=("predict_arguments", lambda turns, candidates: []),
                   joint=("decode", lambda *args, **kwargs: payload)):
            output = analyze_dialogue(TURNS, {"mode": "candidate"})
        self.assertIn("crossturn", output["diagnostics"]["errors"])
        self.assertFalse(output["events"][0]["memory_eligible"])
        self.assertEqual(output["diagnostics"]["memory_eligible_events"], 0)
        self.assertEqual(output["consumer_views"]["life"]["events"], [])

    def test_stage_initialization_failure_is_isolated_and_reuses_the_baseline(self):
        from s90_integrated.decoder import decode_dialogue

        def load(name):
            if name == "s90_lanes.predicate.api":
                raise RuntimeError("private details")
            if name == "s90_lanes.joint.api":
                raise SystemExit(2)
            return import_module(name)

        primary = analyze_dialogue(TURNS)
        for mode in ("candidate", "joint", "shadow"):
            with self.subTest(mode=mode), patch("s90_lanes.integration.api.importlib") as loader, \
                    patch("s90_integrated.decoder.decode_dialogue", wraps=decode_dialogue) as baseline:
                loader.import_module.side_effect = load
                output = analyze_dialogue(TURNS, {"mode": mode})
                baseline.assert_called_once_with(TURNS)
                info = output["diagnostics"]
                self.assertEqual(info["selected"], "s90_integrated")
                self.assertEqual(output["events"], primary["events"])
                self.assertNotIn("private details", json.dumps(output))
                if mode == "shadow":
                    self.assertEqual(info["shadow"]["status"], "FALLBACK")
                    self.assertFalse(info["errors"])
                    self.assertEqual(output["consumer_views"], primary["consumer_views"])
                else:
                    self.assertEqual(info["errors"], {"predicate": "RuntimeError", "joint": "SystemExit"})
                    self.assertFalse(info["missing_modules"])
                    self.assertEqual(info["stages"], {"predicate": "NOT_RUN", "argument": "RUN",
                                                     "crossturn": "RUN", "joint": "NOT_RUN",
                                                     "s90_integrated": "RUN"})

    def test_unusable_baseline_is_checked_once_even_if_all_stages_fail(self):
        def mutated(turns):
            turns[0]["text"] = "changed"
            return result()

        def malformed(turns):
            return dict(result(), candidates=[dict(predicate=P, status="candidate", evidence=None)])

        for bad in (mutated, malformed):
            for mode in ("baseline", "candidate", "shadow"):
                turns = deepcopy(TURNS)
                with self.subTest(mode=mode, failure=bad.__name__), lanes(), \
                        patch("s90_integrated.decoder.decode_dialogue", side_effect=bad) as baseline:
                    output = analyze_dialogue(turns, {"mode": mode})
                    baseline.assert_called_once()
                    self.assertEqual(turns, TURNS)
                    self.assertEqual(output["events"], [])
                    info = output["diagnostics"]
                    self.assertEqual(info["selected"], "empty")
                    self.assertEqual(info["route_mode"], mode)
                    self.assertEqual(info["errors"]["s90_integrated"], "ContractError")
                    self.assertEqual(info["input_mutations"], ["s90_integrated"] if bad is mutated else [])
                    if mode == "shadow":
                        self.assertEqual(info["shadow"]["reason"], "baseline_unavailable")
                    validate_result(output, turns)

    def test_only_active_boundaries_seed_tracker(self):
        offered = [dict(span=P, score=.41, evidence=["fusion:alternative"]),
                   dict(span=THEME, score=.41, evidence=["fusion:boundary"])]

        def resolve(turns, events):
            self.assertEqual([frame["predicate"] for frame in events], [THEME])
            return dict(events=events, entities=[], diagnostics={})

        def decode(turns, candidates, arguments, context_info):
            self.assertEqual([item["span"] for item in candidates], [P, THEME])
            self.assertIsNotNone(context_info)
            return result()

        with lanes(predicate=("predict_candidates", lambda turns: deepcopy(offered)),
                   argument=("predict_arguments", lambda turns, candidates: []),
                   crossturn=("resolve", resolve), joint=("decode", decode)):
            output = analyze_dialogue(TURNS, {"mode": "candidate"})
        self.assertFalse(output["diagnostics"]["errors"])

    def test_complete_path(self):
        calls = []

        def predicates(turns):
            calls.append(("predicate", turns))
            return [dict(span=P, score=.9, kind="state", evidence=["cue"])]

        def arguments(turns, candidates):
            calls.append(("argument", turns))
            self.assertEqual(candidates[0]["span"], P)
            candidates.clear()
            return [dict(predicate=P, role="theme", span=span, confidence=score, evidence=[])
                    for span, score in [(SELF, .1), (THEME, .8)]]

        def resolve(turns, events):
            calls.append(("crossturn", turns))
            self.assertEqual(events[0]["arguments"][0]["span"], THEME)
            self.assertFalse(events[0]["memory_eligible"])
            self.assertEqual(events[0]["status"], "candidate")
            return dict(events=events, entities=[{"span": SELF}], diagnostics={"resolved": True})

        def decode(turns, candidates, argument_candidates, context_info):
            calls.append(("joint", turns))
            self.assertEqual(len(candidates), 1)
            self.assertEqual(len(argument_candidates), 2)
            self.assertTrue(context_info["diagnostics"]["resolved"])
            out = result(event())
            out.update(entities=context_info["entities"], argument_candidates=argument_candidates,
                       candidates=[dict(predicate=P, confidence=.9, status="candidate")])
            return out

        turns = deepcopy(TURNS)
        with lanes(predicate=("predict_candidates", predicates), argument=("predict_arguments", arguments),
                   crossturn=("resolve", resolve), joint=("decode", decode)), \
                patch("s90_integrated.decoder.decode_dialogue") as fallback:
            r = analyze_dialogue(turns, {"mode": "joint"})
        fallback.assert_not_called()
        self.assertEqual([name for name, _ in calls], ["predicate", "argument", "crossturn", "joint"])
        self.assertTrue(all(t == TURNS for _, t in calls))
        self.assertEqual(turns, TURNS)
        self.assertEqual(r["diagnostics"]["missing_modules"], [])
        self.assertEqual(r["diagnostics"]["selected"], "joint")
        self.assertEqual(r["diagnostics"]["route"], "test")
        self.assertEqual(r["entities"], [{"span": SELF}])
        self.assertEqual(r["engine_version"], ENGINE_VERSION)
        self.assertGreaterEqual(r["elapsed_ms"], 0)
        self.assertEqual(r, validate_result(r, TURNS))
        self.assertEqual(json.loads(json.dumps(r)), r)
        self.assertEqual(len(r["consumer_views"]["attention"]["argument_candidates"]), 2)
        self.assertEqual(r["consumer_views"]["attention"]["events"], r["events"])

    def test_real_baseline_only_once(self):
        from s90_integrated.decoder import decode_dialogue
        with lanes(), patch("s90_integrated.decoder.decode_dialogue", wraps=decode_dialogue) as fallback:
            r = analyze_dialogue(TURNS)
        fallback.assert_called_once_with(TURNS)
        self.assertEqual(r["schema"], SCHEMA)
        self.assertEqual(r["diagnostics"]["selected"], "s90_integrated")
        self.assertEqual(r["diagnostics"]["missing_modules"], [])
        self.assertEqual(r["diagnostics"]["route_mode"], "baseline")
        self.assertTrue(r["events"])
        self.assertEqual(r["consumer_views"]["life"]["events"], [])
        self.assertTrue(r["consumer_views"]["emotion"]["events"])
        for group in ("triples", "candidates", "argument_candidates", "entities", "events"):
            for item in r[group]:
                for key in ("predicate", "span"):
                    if key in item:
                        self.assertEqual(validate_span(item[key], TURNS), item[key])
        self.assertEqual(r["events"][0]["predicate"], P)

    def test_partial_import_and_bad_turn_mutation(self):
        def bad(turns):
            turns[0]["text"] = ""
            return []

        def decode(turns, candidates, argument_candidates, context_info):
            self.assertEqual(turns, TURNS)
            self.assertTrue(any(c["span"] == P for c in candidates))
            self.assertTrue(argument_candidates)
            self.assertIsNone(context_info)
            return result(event())

        original = deepcopy(TURNS)
        with lanes(predicate=("predict_candidates", bad), joint=("decode", decode)):
            r = analyze_dialogue(original, {"mode": "joint"})
        self.assertEqual(r["diagnostics"]["selected"], "joint")
        self.assertEqual(r["diagnostics"]["errors"]["predicate"], "ContractError")
        self.assertEqual(r["diagnostics"]["input_mutations"], ["predicate"])
        self.assertEqual(original, TURNS)

    def test_malformed_auxiliary_spans_and_failing_joint(self):
        for field in ("argument_candidates", "triples", "entities", "events", "candidates"):
            payload = result()
            payload[field] = [dict(predicate=P, role="actor", span=[0, 1, 2], status="candidate")]
            with self.subTest(field=field):
                r = decode_with(payload)
                self.assertEqual(r["diagnostics"]["selected"], "s90_integrated")
                self.assertIn("joint", r["diagnostics"]["errors"])

    def test_unavailable_baseline_no_exception_or_message_leak(self):
        with lanes(), patch("s90_integrated.decoder.decode_dialogue", side_effect=OSError("private data")):
            r = analyze_dialogue(TURNS)
        self.assertEqual(validate_result(r, TURNS), r)
        self.assertEqual(r["events"], [])
        self.assertEqual(r["diagnostics"]["selected"], "empty")
        self.assertIn("s90_integrated", r["diagnostics"]["missing_modules"])
        self.assertNotIn("private data", json.dumps(r))

    def test_optional_stage_cannot_exit_the_cli(self):
        def exit_stage(*args, **kwargs):
            raise SystemExit(2)

        with lanes(joint=("decode", exit_stage)):
            output = analyze_dialogue(TURNS, {"mode": "joint"})
        self.assertEqual(output["diagnostics"]["errors"]["joint"], "SystemExit")
        self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")

    def test_invalid_turn(self):
        for bad in (None, [], [{}], [{"speaker": "A", "text": " "}],
                    [{"speaker": "\udc00", "text": "你好"}],
                    [{"speaker": "user", "text": "\ud800"}]):
            r = analyze_dialogue(bad)
            self.assertEqual(r["diagnostics"]["errors"]["input"], "invalid_turns")
            self.assertEqual(r["events"], [])
            self.assertEqual(validate_result(r, []), r)

    def test_nested_predicate_and_invalid_unicode_payload_fall_back(self):
        for invalid in (event(arguments=[dict(role="actor", span=SELF, predicate=[0, 0, 1])]),
                        event(arguments=[dict(role="actor", span=SELF, predicate=[1, 1, 3])]),
                        event(lemma="\ud800")):
            with self.subTest(invalid=invalid):
                output = decode_with(result(invalid))
                self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")
                self.assertIn("joint", output["diagnostics"]["errors"])
                json.dumps(output, ensure_ascii=False).encode("utf-8")

    def test_complex_utf16_and_repeated_fallback(self):
        turns = [{"speaker": "user", "text": "𠮷🧑🏽‍💻我喜欢小花。"}]
        before = deepcopy(turns)
        with lanes():
            first = analyze_dialogue(turns)
            second = analyze_dialogue(turns)
        self.assertEqual(turns, before)
        self.assertEqual(first["events"], second["events"])
        self.assertEqual(first["consumer_views"], second["consumer_views"])
        self.assertIn([0, 10, 12], [frame["predicate"] for frame in first["events"]])
        for offset in (1, 3, 5, 8):
            with self.subTest(split=offset):
                broken = result(event(predicate=[0, offset, 12], arguments=[]))
                output = decode_with(broken, turns=turns)
                self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")


class ConsumptionTests(unittest.TestCase):
    def test_conflicting_subject_evidence_blocks_life_only(self):
        for change in (dict(subject_is_self=False), dict(unresolved=None),
                       dict(source="self", arguments=[], subject_is_self=False),
                       dict(arguments=[dict(role="actor", span=SELF, status="unknown")]),
                       dict(arguments=[dict(role="actor", span=SELF, unresolved=True)])):
            with self.subTest(change=change):
                views = decode_with(result(event(**change)))["consumer_views"]
                self.assertEqual(views["life"]["events"], [])
                self.assertEqual(len(views["core"]["events"]), 1)

    def test_quote_boundaries_with_incorrect_self_attribution(self):
        for opening, closing in (("“", "”"), ("「", "」"), ('"', '"')):
            with self.subTest(opening=opening):
                turns = [{"speaker": "user", "text": f"𠮷说{opening}我喜欢花{closing}，我喜欢茶。"}]
                quoted = event(predicate=[0, 5, 7], arguments=[dict(role="experiencer", span=[0, 4, 5])])
                personal = event(id="e1", predicate=[0, 11, 13],
                                 arguments=[dict(role="experiencer", span=[0, 10, 11])])
                views = decode_with(result(quoted, personal), turns=turns)["consumer_views"]
                self.assertEqual(views["emotion"]["events"], [quoted, personal])
                self.assertEqual(views["life"]["events"], [personal])
                personal["arguments"][0]["span"] = [0, 4, 5]
                views = decode_with(result(personal), turns=turns)["consumer_views"]
                self.assertEqual(views["life"]["events"], [])

    def test_threshold_clamps_before_numeric_conversion(self):
        high = decode_with(result(event()), {"attention_threshold": 10**400})
        low = decode_with(result(event()), {"attention_threshold": -(10**400)})
        self.assertEqual(high["consumer_views"]["attention"]["events"], high["events"])
        self.assertEqual(low["consumer_views"]["attention"]["events"], [])
        self.assertEqual(high["events"], low["events"])

    def test_personal_and_read_only(self):
        r = decode_with(result(event()))
        v = r["consumer_views"]
        self.assertEqual(set(v), {"core", "emotion", "attention", "life"})
        for name in ("core", "emotion", "life"):
            self.assertEqual(v[name]["events"], r["events"])
        self.assertEqual(v["attention"]["events"], [])
        with self.assertRaises(TypeError):
            v["life"]["events"].append({})
        with self.assertRaises(TypeError):
            v["core"]["events"][0]["arguments"][0]["span"][1] += 1
        with self.assertRaises(TypeError):
            v["emotion"].update(events=[])
        r["events"][0]["arguments"].clear()
        self.assertEqual(v["life"]["events"][0]["arguments"][0]["span"], SELF)

    def test_unsafe_or_uncertain_never_enters_life(self):
        for change in (dict(source="reported"), dict(source="quoted"), dict(source="other"),
                       dict(quoted=True), dict(revoked=True), dict(hypothetical=True), dict(negated=True),
                       dict(unresolved=True), dict(memory_eligible=1), dict(memory_eligible=False),
                       dict(factuality="possible"), dict(status="unknown"), dict(factuality="not_asserted"),
                       dict(predicate=[1, 1, 3]), dict(speaker="peer"),
                       dict(arguments=[dict(role="actor", span=THEME)]),
                       dict(arguments=[dict(role="experiencer", span=[1, 0, 1])])):
            with self.subTest(change=change):
                v = decode_with(result(event(**change)))["consumer_views"]
                self.assertEqual(v["life"]["events"], [])
                self.assertEqual(v["emotion"]["events"][0]["source"], change.get("source", "speaker"))
                self.assertTrue(v["core"]["events"])

    def test_custom_speaker_and_non_emotional_frame(self):
        payload = result(event(kind="action", predicate=[1, 1, 3],
                               arguments=[dict(role="actor", span=[1, 0, 1])]))
        v = decode_with(payload, {"self_speaker": "peer"})["consumer_views"]
        self.assertEqual(len(v["life"]["events"]), 1)
        self.assertEqual(v["emotion"]["events"], [])

    def test_attention_ambiguity_confidence_and_pending(self):
        for change in (dict(confidence=.2), dict(unresolved=True), dict(status="possible"),
                       dict(alternatives=[{"id": "alt"}])):
            v = decode_with(result(event(**change)))["consumer_views"]
            self.assertTrue(v["attention"]["events"])
        payload = result(event())
        payload["candidates"] = [dict(predicate=p, confidence=.85, status="candidate")
                                 for p in (P, [0, 3, 4], [1, 1, 3])]
        v = decode_with(payload)["consumer_views"]
        self.assertEqual(len(v["attention"]["candidates"]), 3)
        self.assertTrue(v["attention"]["events"])
        v = decode_with(result(event()), {"attention_threshold": .95})["consumer_views"]
        self.assertTrue(v["attention"]["events"])


class RoutingTests(unittest.TestCase):
    def test_default_is_safe_baseline_and_skips_optional_stages(self):
        calls = []

        def forbidden(*args, **kwargs):
            calls.append(True)
            raise AssertionError("optional stage called")

        from s90_integrated.decoder import decode_dialogue
        with lanes(predicate=("predict_candidates", forbidden),
                   argument=("predict_arguments", forbidden),
                   crossturn=("resolve", forbidden), joint=("decode", forbidden)), \
                patch("s90_integrated.decoder.decode_dialogue", wraps=decode_dialogue) as baseline:
            output = analyze_dialogue(TURNS)
        baseline.assert_called_once_with(TURNS)
        self.assertEqual(calls, [])
        self.assertEqual(output["diagnostics"]["route_mode"], "baseline")
        self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")

    def test_candidate_route_is_explicit(self):
        payload = result(event())
        output = decode_with(payload, {"mode": "candidate"})
        self.assertEqual(output["diagnostics"]["route_mode"], "candidate")
        self.assertEqual(output["diagnostics"]["selected"], "candidate")
        self.assertEqual(output["events"], payload["events"])

    def test_shadow_keeps_baseline_views_and_reports_counts_only(self):
        payload = result(event(predicate=[1, 1, 3], arguments=[]))
        from s90_integrated.decoder import decode_dialogue
        with lanes(predicate=("predict_candidates", lambda turns: []),
                   argument=("predict_arguments", lambda turns, candidates: []),
                   crossturn=("resolve", lambda *args: dict(events=[], entities=[], diagnostics={})),
                   joint=("decode", lambda *args, **kwargs: deepcopy(payload))), \
                patch("s90_integrated.decoder.decode_dialogue", wraps=decode_dialogue) as baseline:
            output = analyze_dialogue(TURNS, {"mode": "shadow"})
        baseline.assert_called_once_with(TURNS)
        report = output["diagnostics"]["shadow"]
        self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")
        self.assertEqual(output["consumer_views"]["core"]["events"], output["events"])
        self.assertEqual(report["status"], "RUN")
        self.assertEqual(report["shadow_selected"], "candidate")
        self.assertTrue(report["no_original_text"])
        self.assertNotIn("🎈我喜欢小花。", json.dumps(report, ensure_ascii=False))
        self.assertNotIn("我担心小花。", json.dumps(report, ensure_ascii=False))

    def test_shadow_does_not_promote_after_baseline_failure(self):
        payload = result(event())
        with lanes(joint=("decode", lambda *args, **kwargs: deepcopy(payload))), \
                patch("s90_integrated.decoder.decode_dialogue", side_effect=OSError("private data")):
            output = analyze_dialogue(TURNS, {"mode": "shadow"})
        self.assertEqual(output["diagnostics"]["selected"], "empty")
        self.assertEqual(output["diagnostics"]["shadow"]["status"], "NOT_RUN")
        self.assertEqual(output["diagnostics"]["shadow"]["reason"], "baseline_unavailable")
        self.assertEqual(output["events"], [])

    def test_shadow_fallback_cannot_revoke_the_primary_grant(self):
        primary = result(event())
        primary["diagnostics"]["memory_eligible_events"] = 1
        with lanes(), patch("s90_integrated.decoder.decode_dialogue", return_value=primary) as baseline:
            output = analyze_dialogue(TURNS, {"mode": "shadow", "state_subjects": True})
        baseline.assert_called_once_with(TURNS)
        info = output["diagnostics"]
        self.assertEqual(info["shadow"]["status"], "FALLBACK")
        self.assertEqual(info["shadow"]["state_subjects"], {"status": "NOT_RUN"})
        self.assertNotIn("state_subjects", info)
        self.assertEqual(info["memory_eligible_events"], 1)
        self.assertIs(output["events"][0]["memory_eligible"], True)
        self.assertEqual(output["consumer_views"]["life"]["events"], [event()])

    def test_invalid_mode_falls_back_without_running_candidate(self):
        calls = []

        def forbidden(*args, **kwargs):
            calls.append(True)
            raise AssertionError("candidate stage called")

        with lanes(predicate=("predict_candidates", forbidden), joint=("decode", forbidden)):
            output = analyze_dialogue(TURNS, {"mode": "not-a-route"})
        self.assertEqual(calls, [])
        self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")
        self.assertEqual(output["diagnostics"]["config_fallback"], "baseline")
        self.assertEqual(output["diagnostics"]["errors"]["config"], "invalid_mode")

    def test_runtime_stage_error_is_not_reported_as_missing_module(self):
        def broken(*args, **kwargs):
            raise ValueError("private data")

        with lanes(joint=("decode", broken)):
            output = analyze_dialogue(TURNS, {"mode": "candidate"})
        self.assertEqual(output["diagnostics"]["errors"]["joint"], "ValueError")
        self.assertNotIn("joint", output["diagnostics"]["missing_modules"])
        self.assertNotIn("private data", json.dumps(output))
