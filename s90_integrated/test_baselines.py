"""Read-only baseline adapters. Use synthetic cases and public train only."""
from copy import deepcopy
from importlib.util import find_spec, module_from_spec
import sys
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import check_projection
from .schema import validate_result


class PackageInputs(TestCase):
    def test_mentions_uses_its_own_linker(self):
        from link87 import core
        spec = find_spec("mention88.mentions")
        mentions = module_from_spec(spec)
        previous = sys.path.copy()
        with patch.dict(sys.modules, {"core": object()}):
            spec.loader.exec_module(mentions)
            self.assertIs(mentions.core, core)
        self.assertEqual(sys.path, previous)

    def test_changed_head_after_success_never_falls_back(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from . import baselines as b
        from .decoder import RouteUnavailable
        turns = read_rows("train")[0]["turns"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (b.FIT, b.HEAD):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes((b.ROOT / name).read_bytes())
            with patch.object(b, "ROOT", root):
                self.assertTrue(b.local_s89_fit88(turns)["triples"])
                head = root / b.HEAD
                head.write_bytes(head.read_bytes() + b" ")
                with self.assertRaisesRegex(RouteUnavailable, "changed baseline file"):
                    b.local_s89_fit88(turns)
                head.unlink()
                with self.assertRaisesRegex(RouteUnavailable, "unavailable baseline file"):
                    b.local_s89_fit88(turns)
                with self.assertRaisesRegex(RouteUnavailable, "link87.json"):
                    b.local_s89_link87(turns)
                with self.assertRaisesRegex(RouteUnavailable, "S88.json"):
                    b.s88_original(turns)


class PinnedBaseline(TestCase):
    def test_real_upstream_and_full_candidate_pools(self):
        from . import baselines
        reference = [
            (baselines.s88_original, [(7, 92, 2), (6, 27, 2), (7, 94, 2)]),
            (baselines.local_s89_fit88, [(37, 92, 4), (37, 27, 2), (37, 94, 4)]),
        ]
        for predict, counts in reference:
            for row, expected, upstream in zip(read_rows("train")[:3], counts, (3, 2, 3), strict=True):
                turns = deepcopy(row["turns"])
                result = predict(turns)
                self.assertEqual(turns, row["turns"])
                validate_result(result, turns)
                check_projection(result)
                self.assertEqual(result["diagnostics"]["base_triples"], upstream)
                self.assertEqual(tuple(len(result[k]) for k in
                                       ("candidates", "argument_candidates", "triples")), expected)
                origin = result["provenance"]
                self.assertEqual(origin["route"], predict.__name__)
                self.assertEqual(origin["mode"], "baseline")
                for field in ("events", "candidates", "argument_candidates", "triples"):
                    for obj in result[field]:
                        for part in [obj, *obj.get("arguments", [])]:
                            self.assertEqual(part["provenance"], origin)

    def test_link87_is_a_distinct_weight_control_and_cache_is_unused(self):
        from . import baselines as b
        from pred89 import propose
        turns = read_rows("train")[2]["turns"]
        with patch.object(propose, "_MODEL", {"broken": True}):
            for fn, joint in ((b.local_s89_fit88, b.FIT), (b.local_s89_link87, b.LINK)):
                result = fn(turns)
                self.assertEqual(result["diagnostics"]["weights"],
                                 {name: b.WEIGHTS[name] for name in [joint, b.HEAD]})
                self.assertEqual(len(result["candidates"]), 37)
                self.assertEqual(len(result["triples"]), 4)
                self.assertEqual(propose._MODEL, {"broken": True})

    def test_nested_call_on_another_thread_does_not_merge_candidates(self):
        from concurrent.futures import ThreadPoolExecutor
        from . import baselines as b
        outer, inner = [r["turns"] for r in read_rows("train")[1:3]]
        expected = [b.local_s89_fit88(t) for t in (outer, inner)]
        self.assertEqual([len(out["argument_candidates"]) for out in expected], [27, 94])
        original = b.joint89.process_dialogue
        original_linker = b.core.featurize_link
        original_path = sys.path.copy()
        nested = []

        def interleave(turns, base, deps, model):
            self.assertIs(b.core.featurize_link, original_linker)
            if turns == outer:
                nested.append(pool.submit(b.local_s89_fit88, inner).result(timeout=10))
            return original(turns, base, deps, model)

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(
                b.joint89, "process_dialogue", interleave):
            actual = b.local_s89_fit88(outer)
        self.assertEqual([actual, *nested], expected)
        self.assertEqual(sys.path, original_path)

    def test_prefix_utf16_and_a_real_empty_upstream(self):
        from . import baselines as b
        turns = [dict(speaker="甲", text="🎈小池买了花瓶。"), dict(speaker="乙", text="她后来又摔坏了。")]
        for fn in (b.s88_original, b.local_s89_fit88, b.local_s89_link87):
            with self.subTest(fn=fn.__name__):
                prefix = fn(turns[:1])
                full = fn(turns)
                for key in ("events", "triples", "candidates", "argument_candidates"):
                    self.assertEqual(prefix[key], [r for r in full[key] if r["predicate"][0] == 0])
                empty = fn([dict(speaker="甲", text="……")])
                self.assertEqual(empty["diagnostics"]["base_triples"], 0)
                self.assertFalse(empty["triples"])

    def test_invalid_observed_links_and_duplicate_slots_are_rejected(self):
        from . import baselines as b
        from .schema import ContractError
        turns = [dict(speaker="甲", text="我去。"), dict(speaker="乙", text="嗯。")]
        trace = b._LinkTrace([])
        trace.proposed.add((0, 1, 2))
        for pred, role, span in [((0, 0, 1), "actor", (0, 0, 1)),
                                 ((0, 1, 2), "actor", (1, 0, 1)),
                                 ((0, 1, 2), "time", (0, 0, 1)),
                                 ((False, 1, 2), "actor", (0, 0, 1))]:
            with self.subTest(pred=pred, role=role, span=span), self.assertRaises(ContractError):
                trace.pool = {(pred, role, span)}
                b._result(turns, "s88_original", trace, [], 0)
        item = dict(predicate=[0, 1, 2], role="actor", span=[0, 0, 1], confidence=.5)
        trace.pool = set()
        with self.assertRaises(ContractError):
            b._result(turns, "s88_original", trace, [item], 0)
        trace.pool.add(((0, 1, 2), "actor", (0, 0, 1)))
        with self.assertRaises(ContractError):
            b._result(turns, "s88_original", trace, [item, item], 0)

    def test_coordinate_types_are_checked_before_deduplication(self):
        from . import baselines as b
        from .schema import ContractError
        trace = b._LinkTrace([])
        trace.pool.add(((0, 1, 2), "actor", (0, 0, 1)))
        with patch.object(b.core, "featurize_link", return_value={}):
            with self.assertRaises(ContractError):
                trace.featurize_link(dict(ctx=dict(pred=[0, 1, 2], role="actor"),
                                         cand=dict(span=[0, False, 1])))
