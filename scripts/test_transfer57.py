"""Unit boundaries and serial equivalence to the isolated STUDY56 test harness.

Running this module directly performs the longer dev and probe replay. Only
the legacy reference needs process-level test doubles. The deployment module
and all of its direct inference measurements run outside those contexts.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import process_time_ns
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.argument import link, transfer57 as transfer
from s90_lanes.joint import api as joint


def _dialogue(*lines):
    return [dict(text=line, speaker=str(i % 2)) for i, line in enumerate(lines)]


def _digest(obj):
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sha256(data.encode()).hexdigest()


class PortableTransfer(TestCase):
    def test_pinned_model_and_local_load(self):
        model = transfer._model()
        self.assertEqual(_digest(model["weights"]), "029f91787dd1933d3f1542ace9b21cedd747aa93561c9a0f1ed78a45ac860c48")
        model["weights"].clear()
        self.assertIn("bias", transfer._model()["weights"])
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ContractError, "transfer model"):
                transfer._model()

    def test_invalid_input_fails_closed(self):
        for turns in ([], _dialogue(" "), _dialogue("\ud800")):
            with self.assertRaises(ContractError):
                transfer.propose(turns)
        with self.assertRaises(ContractError):
            transfer.propose(_dialogue("早。"), arm="unknown")

    def test_null_competition_at_extreme_logits(self):
        def choice(bias, n):
            group = [(dict(predicate=[2, 0, 1], span=[i, 0, 1], role="actor", evidence=[]), {})
                     for i in range(n)]
            return transfer._best(group, dict(bias=bias))

        self.assertEqual(choice(0, 1)["confidence"], .5)
        self.assertEqual(choice(-1000, 1)["confidence"], 0.)
        self.assertEqual(choice(1000, 1)["confidence"], 1.)
        tied = choice(1000, 2)
        self.assertEqual((tied["confidence"], tied["span"]), (.5, [1, 0, 1]))
        self.assertFalse(link.select_links(dict(predicate=tied["predicate"]), [tied])[0])

    def test_pairs_and_top_eight_include_surrogate_head(self):
        p = (0, 3, 4)
        index = {p: dict(span=list(p), score=.82, evidence=[])}
        raw = ["🧺里有青椒和苹果及石子".encode("utf-16-le")]
        def edge(role, s):
            return dict(predicate=list(p), role=role, span=list(s), confidence=.9, evidence=[])

        base = [edge("actor", (0, 0, 3)), edge("theme", (0, 4, 6))]
        pairs = transfer._pairs(raw, index, base)
        self.assertEqual(pairs, {0: (((0, 0, 2), (0, 4, 6)), (p, .9))})
        self.assertFalse(transfer._pairs(raw, index, base + [edge("theme", (0, 7, 9))]))
        extra = [edge("recipient", (0, i, i+1)) for i in range(4, 12)]
        sources = transfer._sources(index, base + extra, pairs)[0]
        self.assertEqual(len(sources), 8)
        self.assertEqual(sources[-1][1:], ("location", (0, 0, 2)))

    def test_weak_claim_only_downgrades_unsupported_defaults(self):
        predicate = dict(predicate=[1, 0, 1], confidence=.51)
        option = dict(predicate=[1, 0, 1], role="theme", span=[0, 1, 2], confidence=.94,
                      evidence=[transfer._SLOT])
        self.assertTrue(transfer.requires_support(predicate, [option], [option]))
        self.assertFalse(transfer.requires_support(dict(predicate, confidence=.92), [option], [option]))
        self.assertFalse(transfer.requires_support(predicate, [option], []))
        fact = dict(reason="speaker_assertion", memory_eligible=True, factuality="asserted")
        weak = transfer.guard_claim(fact, True)
        self.assertTrue(weak["unresolved"])
        self.assertFalse(weak["memory_eligible"])
        self.assertEqual(weak["factuality"], "unknown")
        self.assertTrue(fact["memory_eligible"])
        self.assertEqual(transfer.guard_claim(fact, False), fact)
        for reason in ("negation", "future_plan", "reported_source"):
            other = dict(reason=reason, memory_eligible=False)
            self.assertEqual(transfer.guard_claim(other, True), other)

    def test_long_history_and_provenance(self):
        turns = _dialogue("🧺里怎么有青椒？", *(["嗯。"] * 47), "盘里怎么有青椒？", "我放的。")
        out = transfer.propose(turns)
        counts = Counter()
        for item in out["argument_candidates"]:
            p, role, span = transfer._key(item)
            counts[p, role] += 1
            validate_span(item["span"], turns)
            if transfer._SLOT in item["evidence"]:
                self.assertIn(p[0] - span[0], range(1, 5))
        self.assertLessEqual(max(counts.values()), 4)
        self.assertTrue(any(transfer._SHARED in a["evidence"] for a in out["argument_candidates"]))

    def test_reentrant_mixed_strategies(self):
        calls = [(_dialogue("盘里怎么有青椒？", text), arm)
                 for text in ("我放的。", "我买的。", "我没搁。", "我放在柜台。")
                 for arm in ("guard", "postposition")]
        original = deepcopy(calls)
        before = link.refine, link.select_links, joint._factuality
        def invoke(job):
            return transfer.propose(job[0], arm=job[1])

        expected = list(map(invoke, calls))
        self.assertNotEqual(expected[0]["argument_candidates"], expected[1]["argument_candidates"])
        with ThreadPoolExecutor(max_workers=4) as workers:
            actual = list(workers.map(invoke, calls * 4))
        self.assertEqual(actual, expected * 4)
        actual[0]["argument_candidates"].clear()
        self.assertEqual(actual[len(calls)], expected[0])
        self.assertEqual(calls, original)
        self.assertEqual((link.refine, link.select_links, joint._factuality), before)


def _trace_reference(rows, arm):
    """Trace the old, isolated treatment, with no deployment calls under patch."""
    from scripts import study_origin56 as study

    model = transfer._model()
    origin = study.origin
    reference = (partial(origin.prior.extend, weights=model["weights"]) if arm == "guard" else
                 partial(study.transfer, weights=model["weights"], stems=model["stems"]))
    records = []
    plain_fact = joint._factuality

    def capture(turns, candidates, arguments, context, **options):
        pool = reference(turns, candidates, arguments, context, **options)
        records.append(dict(turns=_digest(turns), candidates=_digest(candidates), pool=_digest(pool),
                            frames={}, claims={}))
        return pool

    with origin.support.guarded(True):
        protected_select, protected_fact = link.select_links, joint._factuality

        def select(predicate, options):
            chosen, rejected, conflicts = protected_select(predicate, options)
            records[-1]["frames"][tuple(predicate["predicate"])] = predicate, options, chosen
            return chosen, rejected, conflicts

        def fact(turns, p, context):
            result = protected_fact(turns, p, context)
            records[-1]["claims"][tuple(p)] = plain_fact(turns, p, context), deepcopy(result)
            return result

        with patch.object(link, "select_links", select), patch.object(joint, "_factuality", fact):
            outputs, _ = origin.old.run(rows, capture)
    return records, outputs


def replay():
    from scripts import export_transfer57 as exporter, study_origin56 as study
    from s90_lanes.eval.dataset import read_rows

    snapshot = exporter.REFERENCE.read_bytes()
    if sha256(snapshot).hexdigest() != exporter.REFERENCE_SHA256:
        raise ValueError("changed reference fixture")
    frozen = json.loads(snapshot)
    dev = read_rows("dev")
    probes = list(study.probes())
    if _digest(dev) != frozen["dev"] or _digest(probes) != frozen["probes"]:
        raise ValueError("unexpected replay inputs")
    rows = [dict(id=r["id"], turns=r["turns"]) for r in dev + probes]
    pin = _digest(rows)
    report = {}
    for arm in ("guard", "postposition"):
        records, outputs = _trace_reference(deepcopy(rows), arm)
        for group, expected in ((dev, frozen["arms"][arm]["dev"]["signature"]),
                                (probes, frozen["arms"][arm]["probe_signature"])):
            signature = study.origin.old.reference.signature(outputs[row["id"]] for row in group)
            if signature != expected:
                raise ValueError("legacy route drift")
        counts = Counter()
        elapsed = []
        for row, record in zip(rows, records, strict=True):
            start = process_time_ns()
            result = transfer.propose(row["turns"], arm=arm)
            elapsed.append((process_time_ns() - start) / 1e6)
            pool = result["argument_candidates"]
            if (_digest(pool) != record["pool"] or _digest(result["candidates"]) != record["candidates"]
                    or _digest(row["turns"]) != record["turns"]):
                raise ValueError("portable proposal drift")
            counts.update(dialogues=1, options=len(pool), predicates=len(result["candidates"]),
                          one_hop=sum(transfer._SLOT in item["evidence"] for item in pool),
                          localizers=sum(transfer._LOCATION in item["evidence"] for item in pool))
            for p, (claim, expected) in record["claims"].items():
                weak = transfer.requires_support(*record["frames"][p])
                if _digest(transfer.guard_claim(claim, weak)) != _digest(expected):
                    raise ValueError("weak support guard drift")
                counts.update(claims=1, weak=int(weak), downgraded=int(claim != expected))
        if _digest(rows) != pin:
            raise ValueError("changed batch")
        report[arm] = dict(counts=counts, pools_sha256=_digest([r["pool"] for r in records]),
                           cpu_ms=[round(sorted(elapsed)[ceil(q * len(rows)) - 1], 3) for q in (.50, .95, .99)],
                           dialogues_per_cpu_s=round(len(rows) * 1000 / sum(elapsed), 2))
    return dict(arms=report, inputs=pin, study=exporter.REFERENCE_SHA256, model=transfer.MODEL_SHA256,
                proposal_module=sha256(Path(transfer.__file__).read_bytes()).hexdigest(),
                replay_script=sha256(Path(__file__).read_bytes()).hexdigest(), generated=0,
                dev=len(dev), probes=len(probes), peak_process_kib=study.origin.old.peak_rss_kib())


if __name__ == "__main__":
    print(json.dumps(replay(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
