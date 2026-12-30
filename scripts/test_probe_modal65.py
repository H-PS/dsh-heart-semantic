"""No production decoder or private labels are used in this suite."""
from copy import deepcopy
from dataclasses import replace
import json
from multiprocessing.reduction import ForkingPickler
import time
import unittest

from scripts import probe_modal65 as probe


def fixture(arm):
    running = ("segment_consensus", "state_subjects", "subject_types")
    diag = {k: dict(status="RUN") for k in running}
    diag.update(selected="candidate", route_mode="candidate", errors={}, missing_modules=[],
                input_mutations=[], stages=dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN"),
                history_transfer=dict(status="RUN", policy="postposition"),
                contrastive_negation=dict(status="RUN", policy="contrast-v1"))
    if arm:
        diag["modality"] = dict(status="RUN", policy="scoped")
    events = []
    return dict(schema="heart.semantic.v1", diagnostics=diag, engine_version=probe.VERSIONS[arm],
                events=events, candidates=[], argument_candidates=[], triples=[],
                consumer_views=dict(core=dict(events=events), life=dict(events=[]),
                                    emotion=dict(events=[], self_reports=[])))


def empty_runs():
    rows = probe.corpus()
    runs = []
    for arm in (0, 1):
        answers = [probe.project(r, fixture(arm), arm) for r in rows]
        pair = []
        for reverse in (False, True):
            samples = [(len(rows[i].texts), 11, 9) for i in probe.schedule(rows, reverse)]
            pair.append(dict(cold_ns=100, rss=12, answers=deepcopy(answers), samples=samples))
        runs.append(pair)
    return runs


class ProbeTest(unittest.TestCase):
    def test_balanced_and_unmarked(self):
        rows = probe.corpus()
        self.assertEqual(len(rows), 48)
        for n in (2, 20, 50):
            subset = [r for r in rows if len(r.texts) == n]
            self.assertEqual(len(subset), 16)
            self.assertEqual(sum(t.fact for r in subset for t in r.targets), 16)
            self.assertEqual(sum(t.cue is not None for r in subset for t in r.targets), 10)
        self.assertEqual(probe.config(1), dict(probe.config(0), modality="scoped"))
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a.turns()[:-1], b.turns()[:-1])
            self.assertEqual((a.targets[0].fact, b.targets[0].fact), (True, False))
            self.assertEqual(a.targets[1].fact, b.targets[1].fact)
            for row in (a, b):
                turns = row.turns()
                self.assertTrue(all(set(t) == {"text", "speaker"} for t in turns))
                self.assertEqual(turns[-1]["speaker"], "user")
                self.assertNotRegex(turns[-1]["text"], r"[][<>()]")

    def test_repeated_predicate_and_utf16(self):
        plain, (focus, fixed) = probe.annotate("👩‍🚀<拍>，又[拍]。", 0, "AA", False)
        self.assertEqual((fixed.span, focus.span), ((0, 5, 6), (0, 8, 9)))
        for bad in ((0, 1, 2), (0, 0, 1), (-1, 1, 2), (False, 2, 3), (0, 6, 11), (0, 2, 2)):
            with self.assertRaises(ValueError):
                probe.surface((plain,), bad)
        self.assertEqual(probe.surface((plain,), focus.span), "拍")

    def test_invalid_markers(self):
        for marked in ("我[来]了", "[我]又[来]了", "<我]又[来]了", "[来]<走>()"):
            with self.assertRaises(ValueError):
                probe.annotate(marked, 0, "AA", False)
        with self.assertRaises(ValueError):
            probe.with_cue(probe.corpus()[1].targets[0], "又猜又猜", "猜")

    def test_route_integrity(self):
        for arm in (0, 1):
            probe.check_result(fixture(arm), arm)
            for field, value in (("route_mode", "baseline"), ("errors", {"joint":"bad"}),
                                 ("input_mutations", ["argument"]), ("stages", {}),
                                 ("state_subjects", {"status":"NOT_RUN"}),
                                 ("history_transfer", dict(status="RUN", policy="guard")),
                                 ("modality", dict(status="RUN", policy="local"))):
                out = fixture(arm)
                out["diagnostics"][field] = value
                with self.assertRaises(ValueError, msg=field):
                    probe.check_result(out, arm)

    def test_projection_integrity(self):
        row = probe.corpus()[1]
        out = fixture(1)
        target = row.targets[0]
        event = dict(predicate=target.span, factuality="possible", unresolved=True,
                     status="unknown", memory_eligible=False,
                     attribution=dict(evidence=dict(modality=[target.cue])))
        out["events"].append(event)
        with self.assertRaisesRegex(ValueError, "projection"):
            probe.observe(row, out, 1)
        out["candidates"].append(dict(predicate=target.span))
        self.assertEqual(probe.observe(row, out, 1)[0].modality, (target.cue,))
        out["consumer_views"]["life"]["events"].append(event)
        with self.assertRaisesRegex(ValueError, "permission"):
            probe.observe(row, out, 1)
        out["consumer_views"]["life"]["events"].clear()
        event["attribution"]["evidence"]["modality"] = [[0, 0, 2]]
        with self.assertRaisesRegex(ValueError, "evidence"):
            probe.observe(row, out, 1)

    def test_coordinates_detached_for_pipe(self):
        class ReadOnly(list):
            def extend(self, items):
                raise TypeError("immutable")

        row = probe.corpus()[0]
        out = fixture(0)
        event = dict(predicate=ReadOnly(row.targets[1].span), factuality="asserted",
                     status="asserted", unresolved=False, memory_eligible=True,
                     attribution=dict(evidence={}))
        out["events"].append(event)
        out["candidates"].append(event)
        views = out["consumer_views"]
        views["life"]["events"].append(event)
        views["emotion"] = dict(events=[event], self_reports=[event])
        exported = probe.project(row, out, 0)
        received = ForkingPickler.loads(ForkingPickler.dumps(exported))
        for key in ("life", "reports", "eligible"):
            self.assertEqual(received[key], [list(row.targets[1].span)])
            self.assertIs(type(received[key][0]), list)
        self.assertIsInstance(event["predicate"], ReadOnly)

    def test_no_credit_for_missing_or_abstaining(self):
        target = probe.corpus()[1].targets[0]
        old = probe.Observation(True, "asserted", True, (True, False, False), True)
        new = probe.Observation(True, "uncertain", False, (False, False, False), False, (target.cue,))
        score = probe.score_target(target, old, new)
        self.assertEqual(score["unsafe_to_uncertain"], 1)
        self.assertEqual(score["scoped_cue_exact"], 1)
        for state in ("missing", "uncertain", "duplicate"):
            s = probe.score_target(target, old, replace(new, state=state))
            self.assertEqual((s["unsafe_fixed"], s["scoped_correct"]), (0, 0))
        for cues in ((), (target.cue, target.cue), ((1, 0, 1),)):
            self.assertEqual(probe.score_target(target, old, replace(new, modality=cues))["scoped_cue_exact"], 0)
        self.assertEqual(probe.score_target(target, old, replace(new, state="nonasserted"))["unsafe_fixed"], 1)

    def test_measured_inputs_immutable(self):
        def mutate(turns, config):
            turns[0]["text"] = "替换"
            return fixture(0)

        with self.assertRaisesRegex(ValueError, "mutated request"):
            probe.measure(probe.corpus(), mutate, 0, False, time.perf_counter_ns())

    def test_replay(self):
        runs = json.loads(json.dumps(empty_runs()))
        pin = dict(evaluation=probe.evaluation())
        data = dict(runs=runs, runs_sha256=probe.digest(runs), freeze=probe.digest(pin),
                    summary=probe.recount(runs))
        score = probe.verify(data, pin)
        self.assertEqual((score["targets"], score["pairs"], score["scoped_missing"]), (96, 24, 96))
        self.assertEqual((score["base_correct"], score["scoped_pair_ok"]), (0, 0))
        self.assertEqual(data["summary"]["performance"][probe.VERSIONS[0]]["calls"], 98)
        data["summary"]["scores"]["all"]["targets"] -= 1
        with self.assertRaises(ValueError):
            probe.verify(data, pin)

    def test_tamper_fails_closed(self):
        runs = empty_runs()
        runs[0][1]["answers"].reverse()
        with self.assertRaisesRegex(ValueError, "unstable"):
            probe.recount(runs)
        runs = empty_runs()
        runs[0][0]["samples"].pop()
        with self.assertRaises(ValueError):
            probe.recount(runs)
        for key, value in (("invariant", "wrong"), ("request", "wrong"), ("eligible", [[0, 0, 1]])):
            runs = empty_runs()
            for r in runs[1]:
                r["answers"][0][key] = value
            with self.assertRaises(ValueError, msg=key):
                probe.recount(runs)


if __name__ == "__main__":
    unittest.main()
