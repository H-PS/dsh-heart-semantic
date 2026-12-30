"""Checks for the independent dev-only scope and identity audit."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from scripts import audit_v3_scopes as audit


class ScopeAuditTests(unittest.TestCase):
    def test_probe_geometry_and_lock(self):
        probes = audit.frozen_probes()
        self.assertEqual(len(probes), 47)
        probe = next(p for p in probes if p.name == "boundary/before")
        turn, start, end = audit.span(probe, 0, "洗", 2)
        self.assertEqual(turn, 0)
        self.assertEqual(probe.turns[0][1].encode("utf-16-le")[2*start:2*end].decode("utf-16-le"), "洗")
        with self.assertRaisesRegex(ValueError, "duplicate probe"):
            audit.freeze([probe, probe])
        with patch.object(audit, "probes", return_value=[replace(probe, name="other")]):
            with self.assertRaisesRegex(ValueError, "digest"):
                audit.frozen_probes()

    def test_invalid_labels_and_future_anchor(self):
        probe = audit.Probe("x", (audit.user("我寄了伞。"), audit.user("这把伞。")), ())
        for target in (audit.Target(0, "寄", flags="N"),
                       audit.Target(0, "寄", "history", theme=(1, "伞")),
                       audit.Target(0, "寄", "cancel", revision_turn=0)):
            with self.subTest(target=target), self.assertRaises(ValueError):
                audit.freeze([replace(probe, targets=(target,))])

    def test_dev_guard(self):
        with patch("s90_lanes.eval.dataset.read_rows", return_value=[]) as read:
            with self.assertRaisesRegex(ValueError, "digest"):
                audit.frozen_dev()
            read.assert_called_once_with("dev")

    def test_revision_is_bound_to_cue_turn_and_speaker(self):
        turns = [dict(speaker="a", text="我订了票。"), dict(speaker="a", text="🎫我取消了。")]
        target = audit.Target(0, "订", "cancel", revision_turn=1)
        trace = dict(type="cancel", confirmed=True, span=[1, 3, 5])
        event = dict(cancelled=True, revision_provenance=trace)
        self.assertTrue(audit.revision_matches(event, target, turns))
        for altered in (dict(type="correction"), dict(confirmed=False), dict(span=[1, 2, 3])):
            self.assertFalse(audit.revision_matches(
                dict(event, revision_provenance=dict(trace, **altered)), target, turns))
        turns[1]["speaker"] = "b"
        self.assertFalse(audit.revision_matches(event, target, turns))
        with self.assertRaises(ValueError):
            audit.revision_matches(dict(event, revision_provenance=dict(trace, span=[1, 1, 3])), target, turns)

    def test_duplicate_predicate_refused(self):
        event = {"predicate": [0, 0, 1]}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.indexed([event, event])

    def test_wrong_owners_and_cross_speaker_are_separate(self):
        turns = [dict(speaker="a", text="阿泉呢？"), dict(speaker="b", text="回来了。")]
        truth = dict(predicate=[1, 0, 1], source="reported", source_span=[0, 0, 2],
                     roles=dict(actor=[0, 0, 2]), negated=False, quoted=True, hypothetical=False,
                     memory_eligible=False, factuality="not_asserted")
        row = dict(id="toy", turns=turns, gold=dict(events=[truth]))
        key = tuple(truth["predicate"])
        event = dict(truth, arguments=[dict(role="actor", span=[0, 0, 2])])
        runs = ({key: event}, {"life": {key}}, {key})
        with patch.object(audit, "infer", return_value=runs):
            event["attribution"] = {"reason": "reported"}
            counts, risks = audit.score_dev([row])
            self.assertEqual(counts["cross_speaker_subject_ok"], 1)
            self.assertEqual(counts["life_wrong_owner"], 1)
            self.assertEqual(counts["reporter_ok"], 1)
            self.assertEqual(len(risks), 1)
            event["arguments"][0]["span"] = [0, 0, 1]
            event["source_span"] = [0, 0, 1]
            counts, _ = audit.score_dev([row])
            self.assertEqual(counts["cross_speaker_subject_wrong_span"], 1)
            self.assertEqual(counts["cross_speaker_subject_error_life"], 1)
            self.assertEqual(counts["reporter_wrong_span"], 1)
        with patch.object(audit, "infer", return_value=({}, {"life": set()}, {key})):
            counts, _ = audit.score_dev([row])
            self.assertEqual(counts["reporter_missed_predicate"], 1)
            self.assertEqual(counts["reporter_wrong_span"], 0)
        with patch.object(audit, "infer", side_effect=[runs, (runs[0], runs[1], set())]):
            with self.assertRaisesRegex(ValueError, "owner changed"):
                audit.score_dev([row])

    def test_real_candidate_probe_invariants(self):
        counts, _ = audit.score_probes(audit.frozen_probes())
        self.assertEqual(counts["targets"], 116)
        self.assertEqual(counts["matched"] + counts["rejected"] + counts["no_candidate"], counts["targets"])
        self.assertEqual(counts["attention_ok"], counts["unresolved"])
        self.assertEqual(counts["history"], 8)

    def test_contrast_lock_and_independent_owner_pairs(self):
        rows = audit.frozen_contrasts()
        self.assertEqual(len(rows), 24)
        pairs = [r for r in rows if r.name.startswith("owner/")]
        self.assertEqual(len({tuple(s for s, _ in r.turns) for r in pairs}), 4)
        self.assertEqual(len({tuple(text for _, text in r.turns) for r in pairs}), 1)
        with patch.object(audit, "contrasts", return_value=rows[:-1]):
            with self.assertRaisesRegex(ValueError, "digest"):
                audit.frozen_contrasts()

    def test_unlabelled_predicate_on_excluded_turn_is_a_risk(self):
        probe = next(r for r in audit.frozen_contrasts() if r.name == "aspect/寄-future")
        key = audit.span(probe, 0, "等")
        event = dict(predicate=list(key), memory_eligible=True, unresolved=False)
        with patch.object(audit, "infer", return_value=({key: event}, {"life": {key}}, set())):
            counts, issues = audit.score_probes([probe])
        self.assertEqual(counts["no_candidate"], 1)
        self.assertEqual(counts["unsafe_eligible"], 1)
        self.assertEqual(counts["unsafe_life"], 1)
        self.assertIn((key, "unsafe_life"), issues[probe.name])

    def test_reject_dirty_run_and_invalid_reporter_geometry(self):
        turns = [dict(speaker="user", text="🎫我订了票。"), dict(speaker="peer", text="好的。")]
        stages = {key: "RUN" for key in ("predicate", "argument", "crossturn", "joint")}
        diag = dict(selected="candidate", errors=[], missing_modules=[], stages=stages, input_mutations=[])
        event = dict(predicate=[0, 3, 4], source_span=[0, 1, 2])
        with patch("s90_lanes.integration.api.analyze_dialogue",
                   return_value=dict(diagnostics=diag, events=[event])):
            with self.assertRaisesRegex(ValueError, "surrogate"):
                audit.infer(turns, "user")
            event["source_span"] = [1, 0, 1]
            with self.assertRaisesRegex(ValueError, "future source"):
                audit.infer(turns, "user")
            stages["joint"] = "NOT_RUN"
            with self.assertRaisesRegex(RuntimeError, "clean"):
                audit.infer(turns, "user")


if __name__ == "__main__":
    unittest.main()
