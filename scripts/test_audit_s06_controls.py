"""Counterexamples for the public baseline replay, without loading sealed data."""
from copy import deepcopy
from unittest import TestCase

from s90_integrated.baselines import local_s89_fit88
from s90_lanes.eval.worker import project
from s90_lanes.eval.dataset import read_rows
from scripts import audit_s06_controls as audit


class ControlProof(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = read_rows("train")[0]
        cls.out = project(local_s89_fit88(cls.row["turns"]))

    def test_legacy_reformat_checks_status_before_removing_it(self):
        before = deepcopy(self.out)
        old = audit.as_legacy(before)
        self.assertEqual(before, self.out)
        self.assertNotIn("arguments", old["events"][0])
        self.assertIn("roles", old["events"][0])
        before["events"][0]["status"] = "changed"
        with self.assertRaisesRegex(ValueError, "status"):
            audit.as_legacy(before)

    def test_no_hidden_double_vote_or_wrong_slot(self):
        for field in ("triples", "arguments"):
            out = deepcopy(self.out)
            items = out[field] if field == "triples" else out["events"][0][field]
            items.append(items[0])
            with self.assertRaises(ValueError):
                audit.as_legacy(out)

    def test_prefix_compares_losing_candidates_as_well_as_events(self):
        projected = audit.truncate(self.out, 1)
        self.assertEqual(projected, project(local_s89_fit88(self.row["turns"][:1])))
        tampered = deepcopy(projected)
        tampered["argument_candidates"].pop()
        with self.assertRaisesRegex(ValueError, "prefix"):
            audit.prefix_check(self.out, 1, tampered)
        wrong_type = deepcopy(projected)
        wrong_type["candidates"][0]["predicate"][0] = False
        with self.assertRaisesRegex(ValueError, "prefix"):
            audit.prefix_check(self.out, 1, wrong_type)

    def test_no_event_family_is_not_an_f1_tie_or_a_loss(self):
        rows = [dict(id="empty", family="no-event", gold=dict(events=[])),
                dict(id="single", family="positive",
                     gold=dict(events=[dict(predicate=[0, 1, 2], roles={"actor": [0, 0, 1]})]))]
        blank = dict(candidates=[], argument_candidates=[], triples=[])
        hit = dict(blank, triples=[dict(predicate=[0, 1, 2], role="actor", span=[0, 0, 1])])
        parent = {"empty": blank, "single": blank}
        result = audit.differences(rows, parent, dict(parent, single=hit))
        self.assertIsNone(result["families"]["no-event"]["delta"])
        self.assertIsNone(result["families"]["positive"]["without"])
        self.assertEqual(result["families"]["no-event"]["without"], 1)
        self.assertEqual(result["delta"], 1)

    def test_archived_timings_suffice_for_the_same_measurement_checks(self):
        from s90_lanes.eval.worker import measure
        response = measure([self.row["turns"]], "s90_integrated.baselines:s88_original")
        live = response["performance"]
        perf = {k: live[k] for k in audit.PERF}
        audit.suite._measurements([self.row], dict(perf, model_bytes=100))
