"""Check the new isolated worker and pin offline inventories using only synthetic inputs."""
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.eval import compare_arms as compare, worker
from scripts import replay_s90 as replay

TURNS = [dict(speaker="A", text="盒里怎么有草莓？"), dict(speaker="B", text="我放的。")]


class HistoryEvaluation(TestCase):
    def test_missing_or_replaced_weights_cannot_pass_replay(self):
        arms = {}
        for label, route, extra in (("S90-engine", "s90-engine", ()), *compare.HISTORY_CONTROLS):
            inputs = compare._inventory(compare.ENGINE_INPUTS + extra)
            size = sum(path.stat().st_size for path in compare.ENGINE_WEIGHTS + extra)
            arms[label] = dict(inference_inputs_sha256=inputs, metrics=dict(model_bytes=size))
        for label in ("S89-B", "S90-integrated"):
            arms[label] = dict(inference_inputs_sha256=compare._inventory([compare.MODEL_B]),
                               metrics=dict(model_bytes=compare.MODEL_B.stat().st_size))
        for label in ("research-d", "research-e"):
            arms[label] = dict(inference_inputs_sha256=compare._inventory(compare.RESEARCH_INPUTS),
                               metrics=dict(model_bytes=None))
        replay._check_history(arms)
        for arm in arms.values():
            with patch.dict(arm["metrics"], model_bytes=0), self.assertRaises(ValueError):
                replay._check_history(arms)
            with patch.dict(arm["inference_inputs_sha256"], {"s90_lanes/role_rank.json": "0" * 64}):
                with self.assertRaises(ValueError):
                    replay._check_history(arms)

    def test_unsupported_routes_never_get_scores(self):
        for route in worker.HISTORY_ROUTES:
            result = worker.decode_dialogue(TURNS, route=route)
            with patch.object(worker, "resolve", return_value=lambda _: result):
                measured = worker.measure([TURNS], route=route)
                self.assertGreater(measured["performance"]["runtime_fit_pickle_bytes"], 0)
                self.assertEqual(measured["performance"]["predictor_calls"], 1)
                self.assertNotIn("diagnostics", measured["outputs"][0])
                for field in ("segment_consensus", "state_subjects", "subject_types", "history_transfer"):
                    with self.subTest(route=route, field=field), patch.dict(result["diagnostics"], {field: {}}):
                        with self.assertRaises(worker.RouteUnavailable):
                            worker.measure([TURNS], route=route)
                with patch.dict(result, engine_version="s90-engine/1.12.0"):
                    with self.assertRaises(worker.RouteUnavailable):
                        worker.measure([TURNS], route=route)
                if route in worker.HISTORY_POLICIES:
                    with patch.dict(result["diagnostics"]["history_transfer"], policy="unbound"):
                        with self.assertRaises(worker.RouteUnavailable):
                            worker.measure([TURNS], route=route)

    def test_mixed_versions_and_sets_cannot_mask_broken_output(self):
        for route in worker.ENGINE_ROUTES:
            result = worker.decode_dialogue(TURNS, route=route)
            edges = result["triples"]
            self.assertTrue(edges)
            with patch.object(worker, "resolve", return_value=lambda _: result):
                for target, changes in (
                    (result["provenance"], {"mode": "shadow"}),
                    (result["provenance"], {"artifact": "unverified"}),
                    (result["events"][0]["provenance"], {"mode": "shadow"}),
                    (result, {"triples": []}), (result, {"triples": edges + edges[:1]}),
                ):
                    with self.subTest(route=route), patch.dict(target, changes):
                        with self.assertRaises(worker.RouteUnavailable):
                            worker.measure([TURNS], route=route)
            for edges_override in ([], edges + edges[:1]):
                with self.assertRaises(ValueError):
                    worker.check_projection(worker.project(dict(result, triples=edges_override)))

    def test_exported_counts_must_be_exact_integers(self):
        result = worker.decode_dialogue(TURNS, route="s90-engine-transfer")
        for section, field in (("segment_consensus", "promoted"), ("subject_types", "rescored"),
                               ("history_transfer", "downgraded"), ("state_subjects", "rescored")):
            data = result["diagnostics"][section]
            for invalid in (999, float(data[field]), bool(data[field])):
                with patch.dict(data, {field: invalid}), self.assertRaises(worker.RouteUnavailable):
                    worker._check_history("s90-engine-transfer", result)
