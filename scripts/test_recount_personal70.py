"""Offline personal evidence archive and synthetic geometry checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_personal70 as reviewer
from scripts import recount_personal70 as offline


class FrozenRecount(TestCase):
    def setUp(self):
        self.data = offline.load("controls")
        self.base = offline.load("passage")
        self.trial = offline.load("evidence")

    def test_full_pair_counts_and_intermediate_suppression(self):
        result = offline.audit()
        self.assertEqual(result["live"]["evidence"]["exposed"], ["lost_recall", "tentative"])
        self.assertFalse(result["live"]["evidence"]["lost"])
        self.assertEqual(result["cold"]["evidence"]["lost"], ["fresh_version", "unrelated_tombstone"])
        self.assertIn("grandchild", result["live"]["evidence"]["earlier_only"])
        self.assertNotIn("forbidden", result["live"]["evidence"]["later_hidden"])
        self.assertIn("forbidden", result["live"]["life"]["later_hidden"])
        totals = result["all_active_steps"]
        self.assertEqual([totals[k] for k in ("n", "life", "evidence", "total_decisions", "total_admitted")],
                         [122, 51, 50, 220, 112])

    def test_cannot_fall_back_to_passage_for_missing_or_modified_evidence(self):
        with TemporaryDirectory() as tmp:
            for name in ("controls", "passage"):
                filename = f"PERSONAL70-{name}.json"
                (Path(tmp) / filename).write_bytes((offline.ROOT / filename).read_bytes())
            with patch.object(offline, "ROOT", Path(tmp)):
                with self.assertRaises(FileNotFoundError):
                    offline.audit()
                (Path(tmp) / "PERSONAL70-evidence.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "unrecognized input evidence"):
                    offline.audit()

    def test_incomplete_delivery_extra_delivery_and_hidden_control(self):
        for case, index in (("plain", 0), ("same_revision", 2), ("same_revision", 3)):
            with self.subTest(case=case, index=index):
                trial = deepcopy(self.trial)
                del trial["runs"][case]["steps"][index]
                with self.assertRaisesRegex(ValueError, "delivery grid"):
                    offline.recount(self.data, self.base, trial)
        self.trial["runs"]["plain"]["steps"].append(None)
        with self.assertRaisesRegex(ValueError, "delivery grid"):
            offline.recount(self.data, self.base, self.trial)
        self.trial["runs"]["plain"]["steps"].pop()
        self.trial["runs"]["same_words_peer"]["steps"][0] = self.trial["runs"]["plain"]["cold"]
        with self.assertRaisesRegex(ValueError, "unexpected observation"):
            offline.recount(self.data, self.base, self.trial)

    def test_legacy_drifts_even_when_endpoint_unchanged(self):
        self.trial["runs"]["plain"]["steps"][0]["legacy"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "changed diagnostic"):
            offline.recount(self.data, self.base, self.trial)

    def test_intermediate_denied_current_and_veto_counts(self):
        for update, error in (
            (dict(evidence=True, reasons=[], total_admitted=1), "unsupported admission"),
            (dict(evidence=0), "invalid decision"),
            (dict(reasons=[""]), "veto mismatch"),
            (dict(reasons=["x", "x"]), "veto mismatch"),
            (dict(reasons="context_denied"), "veto mismatch"),
            (dict(total_decisions=True), "decision counts"),
            (dict(total_admitted=1), "decision counts"),
        ):
            with self.subTest(update=update):
                trial = deepcopy(self.trial)
                trial["runs"]["forbidden"]["steps"][0].update(update)
                with self.assertRaisesRegex(ValueError, error):
                    offline.recount(self.data, self.base, trial)

    def test_unobserved_decision_in_unauthorized_window(self):
        self.trial["runs"]["question_denied"]["cold"]["total_decisions"] = 1
        with self.assertRaisesRegex(ValueError, "decision counts"):
            offline.recount(self.data, self.base, self.trial)

    def test_baseline_missing_timing_and_aggregate_drift(self):
        for path, value, error in (
            (("baseline",), None, "wrong baseline"),
            (("generated",), False, "invalid policy"),
            (("timing", "live", "calls"), 122.0, "delivery counts"),
            (("summary", "cold", "dependent", "total_decisions"), 0, "independent count"),
            (("runs", "same_revision", "cold"), None, "delivery grid"),
        ):
            with self.subTest(path=path):
                trial = deepcopy(self.trial)
                dest = trial
                for k in path[:-1]:
                    dest = dest[k]
                dest[path[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    offline.recount(self.data, self.base, trial)

    def test_untouched_target_can_lose_ancestor(self):
        for name in ("revised_ancestor", "withdrawn_ancestor", "expired_ancestor"):
            case = self.data["cases"][name]
            self.assertEqual(offline.availability(case, 2), (True, True, True))
            self.assertEqual(offline.availability(case, 4), (True, False, False))
        forbidden = self.data["cases"]["forbidden"]
        self.assertEqual(offline.availability(forbidden, 1), (True, True, False))
        self.assertEqual(offline.availability(forbidden, 2), (True, False, False))
        forbidden["rows"][0]["reply_to"] = ["a", 1]
        with self.assertRaisesRegex(ValueError, "cyclic reply"):
            offline.availability(forbidden, 1)


class ReviewInputs(TestCase):
    def setUp(self):
        self.window = reviewer.controls()["cases"]["grandchild"]["rows"][:3]
        self.refs = [{k: row[k] for k in ("id", "version", "speaker")} for row in self.window]
        p = [2, 1, 2]
        past = dict(role="theme", span=[0, 3, 5])
        self.event = dict(predicate=p, memory_eligible=True, unresolved=False, status="asserted",
                          factuality="asserted", arguments=[past])
        self.proof = dict(predicate=p, source=self.refs[2], arguments=[dict(past, source=self.refs[0])],
                          dependencies=self.refs[:2])
        self.core = dict(events=[self.event], personal_evidence=[self.proof],
                         review=[dict(predicate=p, reasons=[])])

    def review(self, core):
        return reviewer.check_evidence(core, self.refs, [self.event], self.window)

    def test_historical_role_and_reply_chain_are_independently_bound(self):
        accepted, _ = self.review(self.core)
        self.assertEqual(len(accepted), 1)
        for bad in (self.refs[:1], self.refs[1:2], list(reversed(self.refs[:2]))):
            self.proof["dependencies"] = bad
            with self.assertRaisesRegex(ValueError, "reply dependency"):
                self.review(self.core)
        self.proof["dependencies"] = self.refs[:2]
        self.proof["arguments"][0]["source"] = self.refs[2]
        with self.assertRaisesRegex(ValueError, "argument source"):
            self.review(self.core)

    def test_coordinate_source_and_duplicate_claim_validation(self):
        corrupt = deepcopy(self.core)
        corrupt["personal_evidence"][0]["source"]["version"] = True
        with self.assertRaisesRegex(ValueError, "unsupported source"):
            self.review(corrupt)
        corrupt = deepcopy(self.core)
        corrupt["personal_evidence"][0]["predicate"][1] = True
        with self.assertRaisesRegex(ValueError, "invalid coordinate"):
            self.review(corrupt)
        self.core["review"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate decision"):
            self.review(self.core)
