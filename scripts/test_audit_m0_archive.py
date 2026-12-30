"""Archive reconciliation checks. Never load labels or run any decoder here."""
from unittest import TestCase

from scripts.audit_m0_archive import audit, summarize


def _scene(name, role="result"):
    predicate, span = [0, 0, 1], [0, 1, 2]
    item = dict(predicate=predicate, role=role, span=span)
    event = dict(predicate=predicate, arguments=[dict(role=role, span=span)])
    return dict(id=name, result=dict(events=[event], triples=[item, item], argument_candidates=[]))


class ArchiveTest(TestCase):
    def test_distinct_within_scene_only(self):
        first = _scene("a")
        self.assertEqual(summarize([first, _scene("b")])["outside_by_role"], {"result": 2})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize([first, first])

    def test_missing_nonfixed_or_mismatched_event_is_unexplained(self):
        with self.assertRaisesRegex(ValueError, "not a local fixed"):
            summarize([_scene("a", "theme")])
        row = _scene("b")
        row["result"]["events"].clear()
        with self.assertRaisesRegex(ValueError, "differ"):
            summarize([row])

    def test_fixed_slot_geometry_is_checked_by_role(self):
        time_row = _scene("time", "time")
        with self.assertRaisesRegex(ValueError, "time fixed slot"):
            summarize([time_row])
        result_row = _scene("result")
        result_row["result"]["triples"][0]["span"] = [0, 2, 3]
        result_row["result"]["events"][0]["arguments"][0]["span"] = [0, 2, 3]
        with self.assertRaisesRegex(ValueError, "result fixed slot"):
            summarize([result_row])

    def test_actual_archived_predictions(self):
        arms = audit()["holdout_archived_prediction_consistency"]
        self.assertEqual(arms["external_b"], arms["s90-integrated"])
        summary = arms["external_b"]
        self.assertEqual((summary["scenes"], summary["predicted_distinct_per_scene_sum"],
                          summary["pool_distinct_per_scene_sum"]), (120, 485, 743))
        self.assertEqual(summary["predicted_outside_reported_pool"], 22)
        self.assertEqual(summary["outside_by_role"], {"time": 17, "result": 5})
        self.assertEqual(summary["outside_source"], {
            "fixed_slot.result_after_predicate": 5,
            "fixed_slot.time_before_predicate": 17,
        })
        self.assertEqual(summary["unexplained_outside"], 0)
